use crate::{
    ast::UndefinedDomain,
    interval_set::{
        Branch, BranchMap, DecSignSet, SignSet, Site, TupperInterval, TupperIntervalSet,
    },
    Ternary,
};
use gmp_mpfr_sys::mpfr;
use inari::{const_dec_interval, const_interval, interval, DecInterval, Decoration, Interval};
use itertools::Itertools;
use rug::Float;
use smallvec::{smallvec, SmallVec};
use std::{
    convert::From,
    ops::{Add, Mul, Neg, Sub},
};

mod root;

impl Neg for &TupperIntervalSet {
    type Output = TupperIntervalSet;

    fn neg(self) -> Self::Output {
        let mut rs = Self::Output::new();
        for x in self {
            rs.insert(TupperInterval::new(-x.dec_interval(), x.g));
        }
        rs // Skip normalization since negation does not produce new overlapping intervals.
    }
}

macro_rules! impl_arith_op {
    ($Op:ident, $op:ident) => {
        impl $Op for &TupperIntervalSet {
            type Output = TupperIntervalSet;

            fn $op(self, rhs: &TupperIntervalSet) -> Self::Output {
                let mut rs = Self::Output::new();
                for x in self {
                    for y in rhs {
                        if let Some(g) = x.g.union(y.g) {
                            rs.insert(TupperInterval::new(
                                x.dec_interval().$op(y.dec_interval()),
                                g,
                            ));
                        }
                    }
                }
                rs.normalize(false);
                rs
            }
        }
    };
}

impl_arith_op!(Add, add);
impl_arith_op!(Sub, sub);
impl_arith_op!(Mul, mul);

/// The parity of a function.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Parity {
    None,
    Even,
    Odd,
}

macro_rules! impl_op {
    ($op:ident($x:ident $(,$p:ident: $pt:ty)*), $result:expr) => {
        pub fn $op(&self, $($p: $pt,)*) -> Self {
            let mut rs = Self::new();
            for x in self {
                let $x = x.dec_interval();
                rs.insert(TupperInterval::new($result, x.g));
            }
            rs.normalize(false);
            rs
        }
    };

    ($op:ident($x:ident, $y:ident $(,$p:ident: $pt:ty)*), $result:expr) => {
        pub fn $op(&self, rhs: &Self, $($p: $pt,)*) -> Self {
            let mut rs = Self::new();
            for x in self {
                for y in rhs {
                    if let Some(g) = x.g.union(y.g) {
                        let $x = x.dec_interval();
                        let $y = y.dec_interval();
                        rs.insert(TupperInterval::new($result, g));
                    }
                }
            }
            rs.normalize(false);
            rs
        }
    };
}

fn insert_intervals(
    rs: &mut TupperIntervalSet,
    r: (DecInterval, Option<DecInterval>),
    g: BranchMap,
    site: Option<Site>,
) {
    match r {
        (r0, None) => {
            rs.insert(TupperInterval::new(r0, g));
        }
        (r0, Some(r1)) => {
            if !r0.disjoint(r1) {
                rs.insert(TupperInterval::new(
                    DecInterval::set_dec(
                        r0.interval().unwrap().convex_hull(r1.interval().unwrap()),
                        r0.decoration().min(r1.decoration()),
                    ),
                    g,
                ));
            } else {
                rs.insert(TupperInterval::new(
                    r0,
                    match site {
                        Some(site) => g.inserted(site, Branch::new(0)),
                        _ => g,
                    },
                ));
                rs.insert(TupperInterval::new(
                    r1,
                    match site {
                        Some(site) => g.inserted(site, Branch::new(1)),
                        _ => g,
                    },
                ));
            }
        }
    }
}

type Ranks = SmallVec<[(BranchMap, usize, usize, Decoration); 2]>;

/// Returns `(n.g, na, nb, dec)` for each `n` in the set that contains a valid rank, where
/// `na..=nb` are the 0-based ranks in `n`, and `true` if some `n` contains no valid rank.
/// The ranks are 1-based, and the ones up to `len` are valid.
fn ranks(n: &TupperIntervalSet, len: usize) -> (Ranks, bool) {
    let mut undefined = false;
    let ns = n
        .iter()
        .filter_map(|n| {
            let n0 = n.x - I_ONE;
            let n0_rest = n0.intersection(interval!(0.0, (len - 1) as f64).unwrap());
            let na = n0_rest.inf().ceil() as usize;
            let nb = n0_rest.sup().floor() as usize;
            let dec = if n0.is_singleton() {
                Decoration::Dac.min(n.d)
            } else {
                Decoration::Trv
            };
            if na > nb {
                undefined = true;
                return None;
            }
            Some((n.g, na, nb, dec))
        })
        .collect();
    (ns, undefined)
}

macro_rules! impl_op_cut {
    ($op:ident($x:ident $(,$p:ident: $pt:ty)*), $result:expr) => {
        pub fn $op(&self, $($p: $pt,)* site: Option<Site>) -> Self {
            let mut rs = Self::new();
            for x in self {
                let $x = x.dec_interval();
                insert_intervals(&mut rs, $result, x.g, site);
            }
            rs.normalize(false);
            rs
        }
    };

    ($(#[$meta:meta])* $op:ident($x:ident, $y:ident), $result:expr) => {
        $(#[$meta])*
        pub fn $op(&self, rhs: &Self, site: Option<Site>) -> Self {
            let mut rs = Self::new();
            for x in self {
                for y in rhs {
                    if let Some(g) = x.g.union(y.g) {
                        let $x = x.dec_interval();
                        let $y = y.dec_interval();
                        insert_intervals(&mut rs, $result, g, site);
                    }
                }
            }
            rs.normalize(false);
            rs
        }
    };
}

const I_ZERO: Interval = const_interval!(0.0, 0.0);
const I_ONE: Interval = const_interval!(1.0, 1.0);
const DI_ZERO: DecInterval = const_dec_interval!(0.0, 0.0);
const DI_ONE: DecInterval = const_dec_interval!(1.0, 1.0);

/// Returns the parity of the function f(x) = x^y.
///
/// Precondition: `y` is finite.
fn exponentiation_parity(y: f64) -> Parity {
    if y == y.trunc() {
        // y ∈ ℤ.
        if y == 2.0 * (y / 2.0).trunc() {
            // y ∈ 2ℤ.
            Parity::Even
        } else {
            // y ∈ 2ℤ + 1.
            Parity::Odd
        }
    } else {
        // y is a rational number of the form odd / even.
        Parity::None
    }
}

/// Returns `(z0, Some(z1))` decorated with `dec`, or a single one of them if the other is empty.
fn nonempty_pieces(
    z0: Interval,
    z1: Interval,
    dec: Decoration,
) -> (DecInterval, Option<DecInterval>) {
    let z0 = DecInterval::set_dec(z0, dec);
    let z1 = DecInterval::set_dec(z1, dec);
    if z0.is_empty() {
        (z1, None)
    } else if z1.is_empty() {
        (z0, None)
    } else {
        (z0, Some(z1))
    }
}

fn ternary_to_intervals(t: Ternary) -> (DecInterval, Option<DecInterval>) {
    match t {
        Ternary::False => (DI_ZERO, None),
        Ternary::True => (DI_ONE, None),
        _ => (
            DecInterval::set_dec(I_ZERO, Decoration::Def),
            Some(DecInterval::set_dec(I_ONE, Decoration::Def)),
        ),
    }
}

impl TupperIntervalSet {
    pub fn abs(&self) -> Self {
        let mut rs = Self::new();
        for x in self {
            rs.insert(TupperInterval::new(x.dec_interval().abs(), x.g));
        }
        // Disjoint intervals can be mapped to overlapping ones, e.g., {[-2, -1], [1, 2]} ↦ {[1, 2]}.
        rs.normalize(rs.len() > 1);
        rs
    }

    #[cfg(not(feature = "arb"))]
    impl_op!(acos(x), x.acos());

    #[cfg(not(feature = "arb"))]
    impl_op!(acosh(x), x.acosh());

    #[cfg(not(feature = "arb"))]
    impl_op!(asin(x), x.asin());

    #[cfg(not(feature = "arb"))]
    impl_op!(asinh(x), x.asinh());

    #[cfg(not(feature = "arb"))]
    impl_op!(atan(x), x.atan());

    #[cfg(not(feature = "arb"))]
    pub fn atan2(&self, rhs: &Self, site: Option<Site>) -> Self {
        self.atan2_impl(rhs, site)
    }

    impl_op_cut!(atan2_impl(y, x), {
        let a = x.inf();
        let b = x.sup();
        let c = y.inf();
        let d = y.sup();
        if a == 0.0 && b == 0.0 && c < 0.0 && d > 0.0 {
            let dec = Decoration::Trv;
            (
                DecInterval::set_dec(-Interval::FRAC_PI_2, dec),
                Some(DecInterval::set_dec(Interval::FRAC_PI_2, dec)),
            )
        } else if a < 0.0 && b > 0.0 && c == 0.0 && d == 0.0 {
            let dec = Decoration::Trv;
            (
                DecInterval::set_dec(I_ZERO, dec),
                Some(DecInterval::set_dec(Interval::PI, dec)),
            )
        } else if a < 0.0 && b <= 0.0 && c < 0.0 && d >= 0.0 {
            let dec = if b == 0.0 {
                Decoration::Trv
            } else {
                Decoration::Def.min(x.decoration()).min(y.decoration())
            };
            // y < 0 (thus z < 0) part.
            let z0 = if c == f64::NEG_INFINITY {
                interval!(-Interval::PI.sup(), -Interval::FRAC_PI_2.inf()).unwrap()
            } else {
                let x0 = interval!(b, b).unwrap();
                let y0 = interval!(c, c).unwrap();
                interval!(-Interval::PI.sup(), y0.atan2(x0).sup()).unwrap()
            };
            // y ≥ 0 (thus z > 0) part.
            let x1 = interval!(a, b).unwrap();
            let y1 = interval!(0.0, d).unwrap();
            let z1 = y1.atan2(x1);
            (
                DecInterval::set_dec(z0, dec),
                Some(DecInterval::set_dec(z1, dec)),
            )
        } else {
            // a = b = c = d = 0 goes here.
            (y.atan2(x), None)
        }
    });

    #[cfg(not(feature = "arb"))]
    impl_op!(atanh(x), x.atanh());

    pub fn boole_eq_zero(&self, site: Option<Site>) -> Self {
        let mut rs = self.boole_eq_zero_impl(site);
        rs.normalize_boole(self.decoration(), site);
        rs
    }

    impl_op_cut!(boole_eq_zero_impl(x), {
        ternary_to_intervals(Ternary::from((
            x == DI_ZERO && x.decoration() >= Decoration::Def,
            x.contains(0.0),
        )))
    });

    pub fn boole_le_zero(&self, site: Option<Site>) -> Self {
        let mut rs = self.boole_le_zero_impl(site);
        rs.normalize_boole(self.decoration(), site);
        rs
    }

    impl_op_cut!(boole_le_zero_impl(x), {
        ternary_to_intervals(Ternary::from((
            x.sup() <= 0.0 && x.decoration() >= Decoration::Def,
            x.inf() <= 0.0,
        )))
    });

    pub fn boole_lt_zero(&self, site: Option<Site>) -> Self {
        let mut rs = self.boole_lt_zero_impl(site);
        rs.normalize_boole(self.decoration(), site);
        rs
    }

    impl_op_cut!(boole_lt_zero_impl(x), {
        ternary_to_intervals(Ternary::from((
            x.sup() < 0.0 && x.decoration() >= Decoration::Def,
            x.inf() < 0.0,
        )))
    });

    /// Completes the result of a boole function applied to an interval set
    /// with the decoration `x_dec`.
    fn normalize_boole(&mut self, x_dec: Decoration, site: Option<Site>) {
        if x_dec == Decoration::Trv {
            // The function is 0 where the argument is undefined,
            // which can be on branches that no interval of the argument is on.
            let g = site.map_or(BranchMap::new(), |site| {
                BranchMap::new().inserted(site, Branch::new(0))
            });
            self.insert(TupperInterval::new(DI_ZERO, g));
        }

        // The intervals can have been merged into [0, 1] by normalization.
        let has_zero = self.iter().any(|x| x.x.contains(0.0));
        let has_one = self.iter().any(|x| x.x.contains(1.0));
        match (has_zero, has_one) {
            (true, false) => *self = TupperIntervalSet::from(DI_ZERO),
            (false, true) => *self = TupperIntervalSet::from(DI_ONE),
            // Both values are taken, possibly on different branches, so the function is discontinuous.
            _ => {
                *self = self
                    .iter()
                    .map(|x| {
                        let d = x.d.min(Decoration::Def);
                        TupperInterval::new(DecInterval::set_dec(x.x, d), x.g)
                    })
                    .collect()
            }
        };
    }

    #[cfg(not(feature = "arb"))]
    impl_op!(cos(x), x.cos());

    #[cfg(not(feature = "arb"))]
    impl_op!(cosh(x), x.cosh());

    #[cfg(not(feature = "arb"))]
    pub fn cot(&self, site: Option<Site>) -> Self {
        self.cot_impl(site)
    }

    impl_op_cut!(cot_impl(x), {
        let a = x.inf();
        let b = x.sup();
        let q_nowrap = (x.interval().unwrap() / Interval::PI).floor();
        let qa = q_nowrap.inf();
        let qb = q_nowrap.sup();
        let n = if a == b { 0.0 } else { qb - qa };

        let cont = qb != f64::INFINITY && b <= (interval!(qb, qb).unwrap() * Interval::PI).inf();
        // `a` or `b` is a pole only if it is 0, where the one-sided limit is used.
        let ya = if a == 0.0 { f64::INFINITY } else { cot_ru(a) };
        let yb = if b == 0.0 {
            f64::NEG_INFINITY
        } else {
            cot_rd(b)
        };
        if a == 0.0 && b == 0.0 {
            (DecInterval::EMPTY, None)
        } else if n < 1.0 || n == 1.0 && cont {
            let dec = if x.contains(0.0) {
                Decoration::Trv
            } else {
                x.decoration()
            };
            (DecInterval::set_dec(interval!(yb, ya).unwrap(), dec), None)
        } else if n < 2.0 || n == 2.0 && cont {
            let dec = Decoration::Trv;
            let y0 = interval!(f64::NEG_INFINITY, ya).unwrap();
            let y1 = interval!(yb, f64::INFINITY).unwrap();
            (
                DecInterval::set_dec(y0, dec),
                Some(DecInterval::set_dec(y1, dec)),
            )
        } else {
            (DecInterval::ENTIRE, None)
        }
    });

    #[cfg(not(feature = "arb"))]
    pub fn digamma(&self, site: Option<Site>) -> Self {
        self.polygamma_even_impl(digamma_point, site)
    }

    impl_op_cut!(polygamma_even_impl(x, f: impl Fn(f64) -> Interval), {
        let a = x.inf();
        let b = x.sup();
        let ia = a.ceil();
        let ib = b.floor();
        if ia == ib && a <= 0.0 {
            // ∃i ∈ S : x ∩ S = {i}, where S = {0, -1, …}.
            let dec = Decoration::Trv;
            let x0 = interval!(a, ia).unwrap();
            let x1 = interval!(ia, b).unwrap();
            (
                DecInterval::set_dec(polygamma_even(x0, &f), dec),
                Some(DecInterval::set_dec(polygamma_even(x1, &f), dec)),
            )
        } else {
            let dec = if ia < ib && a <= 0.0 {
                // x ∩ S ≠ ∅.
                Decoration::Trv
            } else {
                x.decoration()
            };
            let x = x.interval().unwrap();
            (DecInterval::set_dec(polygamma_even(x, &f), dec), None)
        }
    });

    impl_op_cut!(div(x, y), {
        let c = y.inf();
        let d = y.sup();
        if c < 0.0 && d > 0.0 {
            let y0 = DecInterval::set_dec(interval!(c, 0.0).unwrap(), y.decoration());
            let y1 = DecInterval::set_dec(interval!(0.0, d).unwrap(), y.decoration());
            (x / y0, Some(x / y1))
        } else {
            (x / y, None)
        }
    });

    #[cfg(not(feature = "arb"))]
    impl_op!(erf(x), {
        DecInterval::set_dec(erf(x.interval().unwrap()), x.decoration())
    });

    #[cfg(not(feature = "arb"))]
    impl_op!(erfc(x), {
        DecInterval::set_dec(erfc(x.interval().unwrap()), x.decoration())
    });

    #[cfg(not(feature = "arb"))]
    impl_op!(exp(x), x.exp());

    #[cfg(not(feature = "arb"))]
    pub fn gamma(&self, site: Option<Site>) -> Self {
        self.gamma_impl(site)
    }

    pub fn gamma_impl(&self, site: Option<Site>) -> Self {
        let mut rs = Self::new();
        for x in self {
            let a = x.x.inf();
            let b = x.x.sup();
            if b <= 0.0 {
                // b ≤ 0.
                if a == b && a == a.floor() {
                    // x is a pole.
                    rs.insert(TupperInterval::new(DecInterval::EMPTY, x.g));
                } else {
                    // Γ(x) = π / (sin(π x) Γ(1 - x)).
                    let one = Self::from(DI_ONE);
                    let pi = Self::from(DecInterval::PI);
                    let mut xs = Self::new();
                    xs.insert(*x);
                    let k = a.floor();
                    // `k + 1.0` can be inexact when the first condition is not met.
                    let sin = if x.x.wid() <= 1.0 && b <= k + 1.0 {
                        let mut sin = Self::new();
                        sin.insert(TupperInterval::new(
                            DecInterval::set_dec(sin_pi_unit(a, b, k), x.d),
                            x.g,
                        ));
                        sin
                    } else {
                        (&pi * &xs).sin()
                    };
                    let gamma = pi.div(&(&sin * &(&one - &xs).gamma(None)), site);
                    rs.extend(gamma);
                }
            } else if a < 0.0 {
                // a < 0 < b.
                let mut xs = Self::new();
                let dec = Decoration::Trv;
                // We cannot use `insert_intervals` here as it merges overlapping intervals.
                xs.insert(TupperInterval::new(
                    DecInterval::set_dec(interval!(a, 0.0).unwrap(), dec),
                    match site {
                        Some(site) => x.g.inserted(site, Branch::new(0)),
                        _ => x.g,
                    },
                ));
                xs.insert(TupperInterval::new(
                    DecInterval::set_dec(interval!(0.0, b).unwrap(), dec),
                    match site {
                        Some(site) => x.g.inserted(site, Branch::new(1)),
                        _ => x.g,
                    },
                ));
                rs.extend(xs.gamma(None));
            } else {
                // 0 ≤ a.
                let dec = if a == 0.0 { Decoration::Trv } else { x.d };
                let y = gamma_nonneg(x.x, |t| interval!(gamma_rd(t), gamma_ru(t)).unwrap());
                rs.insert(TupperInterval::new(DecInterval::set_dec(y, dec), x.g));
            }
        }
        rs.normalize(false);
        rs
    }

    // For x, y ∈ ℚ, the GCD (greatest common divisor) of x and y is defined by extending
    // that of integers:
    //
    //   gcd(x, y) := gcd(q x, q y) / q,
    //
    // where q is any positive integer such that q x, q y ∈ ℤ (e.g., the product of the denominators
    // of x and y).  The value does not depend on the choice of q, since for any such q and q':
    //
    //   gcd(q x, q y) / q = gcd(q q' x, q q' y) / (q q') = gcd(q' x, q' y) / q'.
    //
    // We leave the function undefined for irrational numbers.
    // The Euclidean algorithm works for rational numbers as well:
    //
    //   gcd(x, y) = | |x|              if y = 0,
    //               | gcd(y, x mod y)  otherwise,
    //
    // which follows from the one for integers and (q x) mod (q y) = q (x mod y):
    //
    //   gcd(x, y) = gcd(q x, q y) / q
    //             = | |q x| / q                      if y = 0,
    //               | gcd(q y, (q x) mod (q y)) / q  otherwise,
    //             = | |x|              if y = 0,
    //               | gcd(y, x mod y)  otherwise.
    //
    // For an interval set 𝒳, we write x ∈ 𝒳 if x ∈ X for some X ∈ 𝒳.
    // For intervals X and Y, we define:
    //
    //   ℛ_0 := {X},
    //   ℛ_1 := {Y},
    //   ℛ_k := ℛ_{k-2} mod ℛ_{k-1}  for k ≥ 2,
    //
    //   𝒵_0 := ∅,
    //   𝒵_k := | 𝒵_{k-1} ∪ |ℛ_{k-1}|  if 0 ∈ ℛ_k,
    //          | 𝒵_{k-1}              otherwise,
    //          for k ≥ 1,
    //
    //   gcd(X, Y) := ⋃_{k ≥ 0} 𝒵_k.
    //
    // Proposition 1.  gcd(X, Y) is an interval extension of gcd(x, y), i.e.,
    // gcd(x, y) ∈ gcd(X, Y) for any intervals X and Y and any x ∈ X ∩ ℚ and y ∈ Y ∩ ℚ.
    //
    // Proof.  Let r_0 := x, r_1 := y, and r_k := r_{k-2} mod r_{k-1} for k ≥ 2 while r_{k-1} ≠ 0.
    // Fix q as in the definition of gcd(x, y).  Since (q r_k) is the sequence that the Euclidean
    // algorithm generates from q x and q y, there is a least n ≥ 1 such that r_n = 0.  Then:
    //
    //   gcd(x, y) = gcd(r_0, r_1) = gcd(r_1, r_2) = ⋯ = gcd(r_{n-1}, r_n) = |r_{n-1}|.
    //
    // We show r_k ∈ ℛ_k for 0 ≤ k ≤ n by induction on k.  We have r_0 = x ∈ ℛ_0 and r_1 = y ∈ ℛ_1.
    // For 2 ≤ k ≤ n, if r_{k-2} ∈ ℛ_{k-2} and r_{k-1} ∈ ℛ_{k-1}, then since 𝒳 mod 𝒴 is
    // an interval extension of x mod y:
    //
    //   r_k = r_{k-2} mod r_{k-1} ∈ ℛ_{k-2} mod ℛ_{k-1} = ℛ_k.
    //
    // In particular, 0 = r_n ∈ ℛ_n.  Therefore:
    //
    //   gcd(x, y) = |r_{n-1}| ∈ |ℛ_{n-1}| ⊆ 𝒵_n ⊆ gcd(X, Y).  ∎
    //
    // Proposition 2.  Let X and Y be intervals and k ≥ 2.  If there exists i ∈ {1, …, k - 1}
    // such that:
    //
    //   ℛ_{i-1} = ℛ_{k-1},  ℛ_i = ℛ_k,  𝒵_{i-1} = 𝒵_{k-1},
    //
    // then gcd(X, Y) = 𝒵_{k-1}.  The condition is stated in the form the implementation checks.
    //
    // Proof.  Let s_j := (ℛ_{j-1}, ℛ_j, 𝒵_{j-1}) for j ≥ 1.  By definition, s_{j+1} is determined
    // by s_j alone.  Since s_i = s_k, s_{j+p} = s_j for every j ≥ i, where p := k - i.
    // In particular, 𝒵_{j+p} = 𝒵_j for every j ≥ i - 1.  On the other hand, from 𝒵_0 ⊆ 𝒵_1 ⊆ ⋯
    // and 𝒵_{i-1} = 𝒵_{k-1}, we have 𝒵_{i-1} = 𝒵_i = ⋯ = 𝒵_{k-1}.  Combining the two,
    // 𝒵_j = 𝒵_{k-1} for every j ≥ i - 1.  Also, 𝒵_j ⊆ 𝒵_{i-1} = 𝒵_{k-1} for every j < i - 1.
    // Therefore, gcd(X, Y) = 𝒵_{k-1}.  ∎
    //
    // Proposition 3.  Let X and Y be nonnegative intervals and k ≥ 1.  If ℛ_k = ∅ or
    // [0, sup ℛ_k] ⊆ Z for some Z ∈ 𝒵_k, where sup 𝒳 := max {sup X ∣ X ∈ 𝒳} and sup ∅ := -∞,
    // then gcd(x, y) ∈ 𝒵_k for any x ∈ X ∩ ℚ and y ∈ Y ∩ ℚ.
    //
    // Proof.  Every ℛ_j is nonnegative, and for j ≥ 2, every interval in ℛ_j is contained in
    // [0, sup ℛ_{j-1}], since `modulo` intersects its result with the range of x mod y.
    // By induction, every interval in ℛ_j is contained in [0, sup ℛ_k] for every j ≥ k.
    // Let r_j and n be as in the proof of Proposition 1.  If n ≤ k, then gcd(x, y) ∈ 𝒵_n ⊆ 𝒵_k.
    // Otherwise, ℛ_k ∋ r_k is nonempty, and since n - 1 ≥ k:
    //
    //   gcd(x, y) = r_{n-1} ∈ ℛ_{n-1} ⊆ [0, sup ℛ_k] ⊆ Z.  ∎
    //
    // The implementation normalizes ℛ_k and 𝒵_k, which may replace some of their intervals with
    // the convex hull.  The computed sets are supersets of the defined ones, and normalization
    // does not enlarge the hull of a set, so Propositions 1 and 3 hold for them.  Proposition 2
    // holds for them with = being the equality of the representations, since `modulo` and
    // `normalize` only depend on what `PartialEq` compares: the intervals, their branch maps, and
    // the decoration of the set, which every interval shares.
    pub fn gcd(&self, rhs: &Self, site: Option<Site>) -> Self {
        let mut rs = Self::new();
        // Let x ∈ 𝒳 and y ∈ 𝒴 be rational.  Then |x| ∈ X and |y| ∈ Y for some X ∈ |𝒳| and Y ∈ |𝒴|,
        // and by Proposition 1:
        //
        //   gcd(x, y) = gcd(max(|x|, |y|), min(|x|, |y|)) ∈ gcd(max(X, Y), min(X, Y)).
        //
        // We compute the right-hand side, or a part of it that contains gcd(x, y),
        // for each X ∈ |𝒳| and Y ∈ |𝒴|.
        let xs = &self.abs();
        let ys = &rhs.abs();
        for x in xs {
            for y in ys {
                let Some(g) = x.g.union(y.g) else {
                    continue;
                };
                if x.x.is_singleton() && y.x.is_singleton() {
                    // Run the Euclidean algorithm on the f64 numbers.  For a ≥ 0 and b > 0,
                    // a % b (fmod) is exact and equal to a mod b.  The loop terminates
                    // since b decreases strictly.
                    let mut a = x.x.inf();
                    let mut b = y.x.inf();
                    while b != 0.0 {
                        (a, b) = (b, a % b);
                    }
                    let dec = Decoration::Dac.min(x.d).min(y.d);
                    rs.insert(TupperInterval::new(
                        DecInterval::set_dec(interval!(a, a).unwrap(), dec),
                        g,
                    ));
                } else {
                    // gcd is undefined at the irrational numbers in X or Y.
                    let x = DecInterval::set_dec(x.x, Decoration::Trv);
                    let y = DecInterval::set_dec(y.x, Decoration::Trv);
                    let mut zs = TupperIntervalSet::new();
                    let mut zs_prev = zs.clone();
                    let mut rems: SmallVec<[_; 4]> = smallvec![
                        Self::from(TupperInterval::new(x.max(y), g)),
                        Self::from(TupperInterval::new(x.min(y), g))
                    ];
                    // Let ℛ_k and 𝒵_k be those for gcd(max(X, Y), min(X, Y)).
                    // The k-th iteration (k ≥ 1) starts with, for some j < k:
                    //
                    //   `rems` = [ℛ_j, …, ℛ_k],  `zs` = `zs_prev` = 𝒵_j = ⋯ = 𝒵_{k-1}.
                    'outer: loop {
                        let xs = &rems[rems.len() - 2]; // ℛ_{k-1}
                        let ys = &rems[rems.len() - 1]; // ℛ_k
                        let xs_sup = xs
                            .iter()
                            .map(|x| x.x.sup())
                            .fold(f64::NEG_INFINITY, f64::max);
                        if xs.is_empty()
                            || zs.iter().any(|z| z.x.inf() <= 0.0 && xs_sup <= z.x.sup())
                        {
                            // ℛ_{k-1} = ∅ or [0, sup ℛ_{k-1}] ⊆ Z for some Z ∈ 𝒵_{k-1}, thus k ≥ 2
                            // as ℛ_0 ≠ ∅ and 𝒵_0 = ∅.  By Proposition 3, gcd(x, y) ∈ 𝒵_{k-1}.
                            break;
                        }
                        for i_prime in 0..rems.len() - 2 {
                            // Let i := j + 1 + `i_prime`.  Then `rems[i_prime]` = ℛ_{i-1},
                            // 1 ≤ i < k, and 𝒵_{i-1} = 𝒵_{k-1}.
                            if &rems[i_prime] == xs && &rems[i_prime + 1] == ys {
                                // ℛ_{i-1} = ℛ_{k-1} and ℛ_i = ℛ_k.
                                // By Proposition 2, gcd(X, Y) = 𝒵_{k-1}.
                                break 'outer;
                            }
                        }

                        // ℛ_{k+1}
                        let mut rem = xs.modulo(ys, None);
                        rem.normalize(true);

                        if ys.iter().any(|y| y.x.contains(0.0)) {
                            // |ℛ_{k-1}| = ℛ_{k-1}, as every ℛ_k is nonnegative.
                            zs.extend(xs);
                            zs.normalize(true);
                            // `zs` = 𝒵_k.
                            if zs != zs_prev {
                                // 𝒵_k ≠ 𝒵_{k-1}.  Keep only ℛ_k so that the next iteration
                                // starts with j = k.
                                rems = rems[rems.len() - 1..].into();
                                zs_prev = zs.clone();
                            }
                        }
                        rems.push(rem); // […, ℛ_k, ℛ_{k+1}]
                    }
                    rs.extend(zs_prev);
                }
            }
        }
        rs.normalize(true);
        if let Some(site) = site {
            if rs.len() == 2 {
                // Assign branches.
                rs = rs
                    .into_iter()
                    .enumerate()
                    .map(|(i, x)| {
                        TupperInterval::new(
                            x.dec_interval(),
                            x.g.inserted(site, Branch::new(i as u8)),
                        )
                    })
                    .collect();
            }
        }
        rs
    }

    impl_op!(hypot(x, y), {
        let dec = x.decoration().min(y.decoration());
        let z = hypot(x.interval().unwrap(), y.interval().unwrap());
        DecInterval::set_dec(z, dec)
    });

    pub fn if_then_else(&self, t: &Self, f: &Self) -> Self {
        // The condition is built from boole functions, which are defined everywhere.
        assert!(self.decoration() >= Decoration::Def);
        let mut rs = Self::new();
        for cond in self {
            // `cond.x` can be [0, 1] if many conjunctions and/or disjunctions are involved.
            for (a, xs) in [(0.0, f), (1.0, t)] {
                if cond.x.contains(a) {
                    if xs.decoration() == Decoration::Trv {
                        // `xs` can be undefined on the branches of `cond`,
                        // in which case no interval is inserted below.
                        rs.insert(TupperInterval::from(DecInterval::EMPTY));
                    }
                    for x in xs {
                        if let Some(g) = cond.g.union(x.g) {
                            rs.insert(TupperInterval::new(
                                DecInterval::set_dec(x.x, cond.d.min(x.d)),
                                g,
                            ))
                        }
                    }
                }
            }
        }
        rs.normalize(false);
        rs
    }

    /// Returns the intersection of `self` and `rhs`.
    ///
    /// The decoration of the result is the stronger of the two,
    /// since a decoration is a property of the function rather than of the enclosure.
    ///
    /// If either is a single interval with decoration ≥ [`Decoration::Dac`], the function is continuous
    /// and its image is an interval. The result is then the hull of the intersection.
    ///
    /// Precondition: `self` and `rhs` are enclosures of the same function over the same domain.
    pub fn intersect(&self, rhs: &Self) -> Self {
        let mut rs = Self::new();
        for x in self {
            for y in rhs {
                if let Some(g) = x.g.union(y.g) {
                    let z = x.x.intersection(y.x);
                    if !z.is_empty() {
                        rs.insert(TupperInterval::new(
                            DecInterval::set_dec(z, x.d.max(y.d)),
                            g,
                        ));
                    }
                }
            }
        }
        rs.normalize(false);
        if rs.len() > 1 {
            if let Some(xs) = [self, rhs]
                .into_iter()
                .find(|xs| xs.len() == 1 && xs.decoration() >= Decoration::Dac)
            {
                let g = xs.iter().next().unwrap().g;
                let z = rs
                    .iter()
                    .fold(Interval::EMPTY, |acc, r| acc.convex_hull(r.x));
                rs = TupperInterval::new(DecInterval::set_dec(z, rs.decoration()), g).into();
            }
        }
        rs
    }

    // For x, y ∈ ℚ, the LCM (least common multiple) of x and y is defined as:
    //
    //   lcm(x, y) := | 0                  if x = y = 0,
    //                | |x y| / gcd(x, y)  otherwise.
    //
    // We leave the function undefined for irrational numbers.
    // For intervals X and Y, we define:
    //
    //   lcm(X, Y) := | {[0, 0]}             if X = Y = [0, 0],
    //                | {|X Y|} / gcd(X, Y)  otherwise.
    //
    // Proposition.  lcm(X, Y) is an interval extension of lcm(x, y), i.e.,
    // lcm(x, y) ∈ lcm(X, Y) for any intervals X and Y and any x ∈ X ∩ ℚ and y ∈ Y ∩ ℚ.
    //
    // Proof.  If X = Y = [0, 0], then lcm(x, y) = 0 ∈ lcm(X, Y).
    // Otherwise, lcm(X, Y) = {|X Y|} / gcd(X, Y).  If (x, y) ≠ (0, 0), then gcd(x, y) ≠ 0.
    // Since |x y| ∈ |X Y| and gcd(x, y) ∈ gcd(X, Y) (Proposition 1 of gcd):
    //
    //   lcm(x, y) = |x y| / gcd(x, y) ∈ {|X Y|} / gcd(X, Y) = lcm(X, Y).
    //
    // If x = y = 0, either X or Y is an interval other than [0, 0] that contains 0, thus contains
    // some w ∈ ℚ∖{0}.  By the above, lcm(0, w) ∈ lcm(X, Y) or lcm(w, 0) ∈ lcm(X, Y), and both
    // are equal to 0 = lcm(x, y).  ∎
    pub fn lcm(&self, rhs: &Self, site: Option<Site>) -> Self {
        let mut rs = TupperIntervalSet::new();
        for x in self {
            for y in rhs {
                if let Some(g) = x.g.union(y.g) {
                    if x.x == I_ZERO && y.x == I_ZERO {
                        let dec = Decoration::Dac.min(x.d).min(y.d);
                        rs.insert(TupperInterval::new(DecInterval::set_dec(I_ZERO, dec), g));
                    } else {
                        let xs = &TupperIntervalSet::from(*x);
                        let ys = &TupperIntervalSet::from(*y);
                        let zs = (xs * ys).abs().div(&xs.gcd(ys, site), None);
                        if x.x.contains(0.0) || y.x.contains(0.0) {
                            rs.extend(zs);
                        } else {
                            // For x, y ≠ 0, gcd(q x, q y) ≤ min(|q x|, |q y|) implies
                            // gcd(x, y) ≤ min(|x|, |y|), thus lcm(x, y) ≥ max(|x|, |y|).
                            let lb = interval!(x.x.mig().max(y.x.mig()), f64::INFINITY).unwrap();
                            for z in &zs {
                                let w = z.x.intersection(lb);
                                // Skip empty intervals so as not to weaken the decoration.
                                if !w.is_empty() {
                                    rs.insert(TupperInterval::new(
                                        DecInterval::set_dec(w, z.d),
                                        z.g,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        rs.normalize(false);
        rs
    }

    #[cfg(not(feature = "arb"))]
    impl_op!(ln(x), x.ln());

    pub fn log(&self, rhs: &Self, site: Option<Site>) -> Self {
        self.ln().div(&rhs.ln(), site)
    }

    impl_op!(max(x, y), x.max(y));

    impl_op!(min(x, y), x.min(y));

    // f(x, y) = x - y ⌊x / y⌋.
    impl_op_cut!(modulo(x, y), {
        let a = x.inf();
        let b = y.inf();
        if x.is_singleton() && y.is_singleton() && b != 0.0 {
            // a % b (fmod) is exact and equal to r := a - b trunc(a / b), which has the sign of a
            // and satisfies |r| < |b|.  Thus f(a, b) = r if r = 0 or r has the sign of b,
            // and f(a, b) = r + b otherwise.
            let r = a % b;
            let d = x.decoration().min(y.decoration());
            if r == 0.0 {
                // ⌊x / y⌋ is discontinuous at (a, b).
                (DecInterval::set_dec(I_ZERO, d.min(Decoration::Dac)), None)
            } else if (r < 0.0) == (b < 0.0) {
                (DecInterval::set_dec(interval!(r, r).unwrap(), d), None)
            } else {
                let z = interval!(r, r).unwrap() + interval!(b, b).unwrap();
                (DecInterval::set_dec(z, d), None)
            }
        } else {
            let xy = x / y;
            let q = xy.floor();
            let qa = q.inf();
            let qb = q.sup();
            let range = y.interval().unwrap().convex_hull(I_ZERO);
            // An enclosure of f(x, y) over the points where ⌊x / y⌋ ∈ q.
            let rem = |q: DecInterval| {
                let z = (-y).mul_add(q, x);
                DecInterval::set_dec(z.interval().unwrap().intersection(range), z.decoration())
            };
            if qb - qa == 1.0 {
                let z1 = rem(DecInterval::set_dec(
                    interval!(qb, qb).unwrap(),
                    q.decoration(),
                ));
                if z1.is_empty() {
                    // No point satisfies ⌊x / y⌋ = qb, since it would give f(x, y) ∈ z1.
                    // Thus ⌊x / y⌋ = qa everywhere, and f is continuous where defined.
                    let q0 = interval!(qa, qa).unwrap();
                    let d = xy.decoration().min(Decoration::Dac);
                    (rem(DecInterval::set_dec(q0, d)), None)
                } else {
                    let q0 = DecInterval::set_dec(interval!(qa, qa).unwrap(), q.decoration());
                    (rem(q0), Some(z1))
                }
            } else {
                (rem(q), None)
            }
        }
    });

    // f(x, y) = x - y ⌊x / y + 1/2⌋.
    impl_op_cut!(modulo_centered(x, y), {
        let a = x.inf();
        let b = y.inf();
        if x.is_singleton() && y.is_singleton() && b != 0.0 {
            // a % b (fmod) is exact and equal to r := a - b trunc(a / b), which satisfies
            // |r| < |b|.  f(a, b) is the one of r - |b|, r, and r + |b| that lies in
            // [-|b|/2, |b|/2) if b > 0 and in (-|b|/2, |b|/2] if b < 0.
            // By Sterbenz's lemma, r - |b| and r + |b| are exact when chosen.
            let r = a % b;
            let s = b.abs();
            let z = if 2.0 * r > s || 2.0 * r == s && b > 0.0 {
                r - s
            } else if 2.0 * r < -s || 2.0 * r == -s && b < 0.0 {
                r + s
            } else {
                r
            };
            let d = x.decoration().min(y.decoration());
            let d = if (2.0 * r).abs() == s {
                // ⌊x / y + 1/2⌋ is discontinuous at (a, b).
                d.min(Decoration::Dac)
            } else {
                d
            };
            (DecInterval::set_dec(interval!(z, z).unwrap(), d), None)
        } else {
            let u = x / y + const_dec_interval!(0.5, 0.5);
            let q = u.floor();
            let qa = q.inf();
            let qb = q.sup();
            let h = y.interval().unwrap() * const_interval!(0.5, 0.5);
            let range = h.convex_hull(-h);
            // An enclosure of f(x, y) over the points where ⌊x / y + 1/2⌋ ∈ q.
            let rem = |q: DecInterval| {
                let z = (-y).mul_add(q, x);
                DecInterval::set_dec(z.interval().unwrap().intersection(range), z.decoration())
            };
            if qb - qa == 1.0 {
                let z1 = rem(DecInterval::set_dec(
                    interval!(qb, qb).unwrap(),
                    q.decoration(),
                ));
                if z1.is_empty() {
                    // No point satisfies ⌊x / y + 1/2⌋ = qb, since it would give f(x, y) ∈ z1.
                    // Thus ⌊x / y + 1/2⌋ = qa everywhere, and f is continuous where defined.
                    let q0 = interval!(qa, qa).unwrap();
                    let d = u.decoration().min(Decoration::Dac);
                    (rem(DecInterval::set_dec(q0, d)), None)
                } else {
                    let q0 = DecInterval::set_dec(interval!(qa, qa).unwrap(), q.decoration());
                    (rem(q0), Some(z1))
                }
            } else {
                (rem(q), None)
            }
        }
    });

    pub fn mul_add(&self, rhs: &Self, addend: &Self) -> Self {
        let mut rs = Self::new();
        for x in self {
            for y in rhs {
                if let Some(g) = x.g.union(y.g) {
                    for z in addend {
                        if let Some(g) = g.union(z.g) {
                            rs.insert(TupperInterval::new(
                                x.dec_interval().mul_add(y.dec_interval(), z.dec_interval()),
                                g,
                            ));
                        }
                    }
                }
            }
        }
        rs.normalize(false);
        rs
    }

    #[cfg(not(feature = "arb"))]
    pub fn pow(&self, rhs: &Self, site: Option<Site>) -> Self {
        self.pow_impl(rhs, site)
    }

    // For any integer n,
    //
    //         | x × ⋯ × x (n copies)  if n > 0,
    //   x^n = | 1                     if n = 0 ∧ x ≠ 0,
    //         | 1 / x^-n              if n < 0,
    //
    // and for any non-integer y,
    //
    //   x^y = | 0              if x = 0 ∧ y > 0,
    //         | exp(y log(x))  otherwise.
    //
    // 0^0 is left undefined.
    impl_op_cut!(pow_impl(x, y), {
        if y.is_singleton() {
            Self::pow_singleton(x, y)
        } else if x.inf() < 0.0 {
            // For x < 0, x^y is defined only for y ∈ ℤ, where x^y = |x|^y if y is even
            // and x^y = -|x|^y if y is odd.
            let dec = Decoration::Trv;
            let x = x.interval().unwrap();
            let y = y.interval().unwrap();
            let c = y.inf();
            let d = y.sup();
            let x_neg_abs = (-x).intersection(const_interval!(0.0, f64::INFINITY));

            // Let Y be the hull of the even (resp. odd) integers in y. Since |x|^y is monotone in y,
            // |x|^Y is the hull of |x|^n over those integers n, whose extremes are the endpoints of Y
            // (Y can only be widened by rounding).
            let y_even = interval!(2.0 * (c / 2.0).ceil(), 2.0 * (d / 2.0).floor());
            // For |c| < 2^53, the smallest odd integer ≥ c is computed exactly, or rounded down
            // due to the rounding error in `c - 1.0`. Otherwise, c is used as a lower bound,
            // as the odd integers near c may not be representable. Likewise for d.
            const TWO_POW_53: f64 = (1u64 << 53) as f64;
            let y_odd = interval!(
                if c.abs() < TWO_POW_53 {
                    2.0 * ((c - 1.0) / 2.0).ceil() + 1.0
                } else {
                    c
                },
                if d.abs() < TWO_POW_53 {
                    2.0 * ((d - 1.0) / 2.0).floor() + 1.0
                } else {
                    d
                }
            );
            let z_even = y_even.map_or(Interval::EMPTY, |y| x_neg_abs.pow(y));
            let z_odd = y_odd.map_or(Interval::EMPTY, |y| -x_neg_abs.pow(y));
            // `Interval::pow` restricts x to x ≥ 0.
            let z_nonneg = z_even.convex_hull(x.pow(y));
            nonempty_pieces(z_odd, z_nonneg, dec)
        } else {
            (x.pow(y), None)
        }
    });

    #[cfg(not(feature = "arb"))]
    pub fn pow_rational(&self, rhs: &Self, site: Option<Site>) -> Self {
        self.pow_rational_impl(rhs, site)
    }

    // For any rational number y = p/q where p and q (> 0) are coprime integers,
    //
    //   x^y = surd(x, q)^p.
    //
    // surd(x, q) is the real-valued qth root of x for odd q,
    // and is the principal qth root of x ≥ 0 for even q. Therefore, for x < 0,
    //
    //         | (-x)^y     if y = (even)/(odd)
    //         |            (x^y is an even function of x),
    //   x^y = | -(-x)^y    if y = (odd)/(odd)
    //         |            (x^y is an odd function of x),
    //         | undefined  otherwise (y = (odd)/(even) or irrational).
    //
    // And for any irrational number y,
    //
    //   x^y = | 0              if x = 0 ∧ y > 0,
    //         | exp(y log(x))  otherwise.
    //
    // 0^0 is left undefined.
    impl_op_cut!(pow_rational_impl(x, y), {
        let a = x.inf();
        if y.is_singleton() {
            Self::pow_singleton(x, y)
        } else if a < 0.0 {
            // a < 0.
            let dec = Decoration::Trv;

            let x = x.interval().unwrap();
            let y = y.interval().unwrap();

            // x^y < 0 part, which comes from
            //   x < 0, y = (odd)/(odd) (x^y is an odd function of x).
            let x0 = x.min(I_ZERO);
            let z0 = DecInterval::set_dec(-(-x0).pow(y), dec);

            // x^y ≥ 0 part, which comes from
            //   x ≥ 0;
            //   x < 0, y = (even)/(odd) (x^y is an even function of x).
            let z1 = DecInterval::set_dec(x.abs().pow(y), dec);

            (z0, Some(z1))
        } else {
            // a ≥ 0.
            (x.pow(y), None)
        }
    });

    #[allow(clippy::many_single_char_names)]
    fn pow_singleton(x: DecInterval, y: DecInterval) -> (DecInterval, Option<DecInterval>) {
        assert!(y.is_singleton());
        let a = x.inf();
        let c = y.inf();
        match exponentiation_parity(c) {
            Parity::None => (x.pow(y), None),
            Parity::Even => {
                let dec = if x.contains(0.0) && c <= 0.0 {
                    Decoration::Trv
                } else {
                    if a > 0.0 || a >= 0.0 && c > 0.0 {
                        Decoration::Com
                    } else {
                        Decoration::Dac
                    }
                    .min(x.decoration())
                    .min(y.decoration())
                };

                let x = x.interval().unwrap();
                let y = y.interval().unwrap();
                let z = DecInterval::set_dec(x.abs().pow(y), dec);
                (z, None)
            }
            Parity::Odd => {
                let dec = if x.contains(0.0) && c < 0.0 {
                    Decoration::Trv
                } else {
                    if a >= 0.0 {
                        Decoration::Com
                    } else {
                        Decoration::Dac
                    }
                    .min(x.decoration())
                    .min(y.decoration())
                };

                let x = x.interval().unwrap();
                let y = y.interval().unwrap();
                // x^y = -(-x)^y for x < 0.
                let z0 = if a < 0.0 {
                    -(-x.min(I_ZERO)).pow(y)
                } else {
                    Interval::EMPTY
                };
                // `Interval::pow` restricts x to x ≥ 0.
                let z1 = x.pow(y);

                if c < 0.0 {
                    nonempty_pieces(z0, z1, dec)
                } else {
                    (DecInterval::set_dec(z0.convex_hull(z1), dec), None)
                }
            }
        }
    }

    //       | x × ⋯ × x (n copies)  if n > 0,
    // x^n = | 1                     if n = 0 ∧ x ≠ 0,
    //       | 1 / x^-n              if n < 0.
    impl_op_cut!(pown(x, n: i32), {
        let a = x.inf();
        let b = x.sup();
        if n == 0 {
            if x.contains(0.0) {
                if x.is_singleton() {
                    // x = {0}.
                    (DecInterval::EMPTY, None)
                } else {
                    (DecInterval::set_dec(I_ONE, Decoration::Trv), None)
                }
            } else {
                (DecInterval::set_dec(I_ONE, x.decoration()), None)
            }
        } else if n < 0 && n % 2 == -1 && a < 0.0 && b > 0.0 {
            let x0 = DecInterval::set_dec(interval!(a, 0.0).unwrap(), x.decoration());
            let x1 = DecInterval::set_dec(interval!(0.0, b).unwrap(), x.decoration());
            (x0.powi(n), Some(x1.powi(n)))
        } else {
            (x.powi(n), None)
        }
    });

    pub fn ranked_max(xs: &[&Self], n: &Self, site: Option<Site>) -> Self {
        Self::ranked_min_max(xs, n, site, true)
    }

    pub fn ranked_min(xs: &[&Self], n: &Self, site: Option<Site>) -> Self {
        Self::ranked_min_max(xs, n, site, false)
    }

    fn ranked_min_max(xs: &[&Self], n: &Self, site: Option<Site>, max: bool) -> Self {
        assert!(!xs.is_empty());
        let len = xs.len();
        // Maps a 0-based rank to the index of the element in ascending order.
        let index = |k: usize| if max { len - 1 - k } else { k };
        let (ns, undefined) = ranks(n, len);

        let mut rs = Self::new();
        if undefined {
            // Lowers the decoration to Trv, since the function is undefined for some `n`.
            rs.insert(TupperInterval::new(DecInterval::EMPTY, BranchMap::new()));
        }
        if ns.is_empty() {
            return rs;
        }

        let mut infs = SmallVec::<[f64; 8]>::new();
        let mut sups = SmallVec::<[f64; 8]>::new();
        let mut eval = |ys: &[&TupperInterval]| {
            let Some(g) = ys.iter().try_fold(BranchMap::new(), |g, y| g.union(y.g)) else {
                return;
            };
            let dec = ys.iter().fold(Decoration::Com, |d, y| d.min(y.d));
            // The k-th smallest element is nondecreasing in each argument, thus it lies in
            // [k-th smallest of the infima, k-th smallest of the suprema].
            infs.clear();
            infs.extend(ys.iter().map(|y| y.x.inf()));
            infs.sort_unstable_by(f64::total_cmp);
            sups.clear();
            sups.extend(ys.iter().map(|y| y.x.sup()));
            sups.sort_unstable_by(f64::total_cmp);
            for &(n_g, na, nb, n_dec) in &ns {
                let Some(g) = g.union(n_g) else {
                    continue;
                };
                let y = |k: usize| {
                    let i = index(k);
                    DecInterval::set_dec(interval!(infs[i], sups[i]).unwrap(), dec.min(n_dec))
                };
                if nb == na + 1 {
                    insert_intervals(&mut rs, (y(na), Some(y(nb))), g, site);
                } else {
                    for k in na..=nb {
                        rs.insert(TupperInterval::new(y(k), g));
                    }
                }
            }
        };
        if xs.iter().all(|x| x.len() == 1) {
            let ys = xs
                .iter()
                .map(|x| x.iter().next().unwrap())
                .collect::<SmallVec<[_; 8]>>();
            eval(&ys);
        } else {
            for ys in xs.iter().copied().multi_cartesian_product() {
                eval(&ys);
            }
        }
        rs.normalize(false);
        rs
    }

    // f(x, y) = | Re(sgn(x + i y))  if x > 0,
    //           | 0                 otherwise,
    //         = | x / sqrt(x^2 + y^2)  if x > 0,
    //           | 0                    otherwise.
    impl_op_cut!(re_sign_nonnegative(x, y), {
        /// Returns an enclosure of x / sqrt(x^2 + y^2).
        ///
        /// x^2 + y^2, which can overflow or underflow, is not computed.
        /// The enclosure is within [0, 1], since the ratio and the square root are in [0, 1]
        /// and [1, +∞), respectively, even after outward rounding.
        ///
        /// Precondition: 0 < x < +∞ and 0 ≤ y < +∞.
        fn re_sign_point(x: f64, y: f64) -> Interval {
            if x >= y {
                // x / sqrt(x^2 + y^2) = 1 / sqrt(1 + (y / x)^2).
                let r = interval!(y, y).unwrap() / interval!(x, x).unwrap();
                (I_ONE + r.sqr()).sqrt().recip()
            } else {
                // x / sqrt(x^2 + y^2) = (x / y) / sqrt(1 + (x / y)^2).
                let r = interval!(x, x).unwrap() / interval!(y, y).unwrap();
                r / (I_ONE + r.sqr()).sqrt()
            }
        }

        let x = x.max(DI_ZERO);
        let y = y.abs();
        // 0 ≤ a ∧ 0 ≤ c.
        let a = x.inf();
        let b = x.sup();
        let c = y.inf();
        let d = y.sup();
        let dec = if a == 0.0 && b > 0.0 && c == 0.0 {
            Decoration::Def
        } else {
            Decoration::Dac
        }
        .min(x.decoration())
        .min(y.decoration());
        if d == 0.0 {
            if b == 0.0 {
                let z = DecInterval::set_dec(I_ZERO, dec);
                (z, None)
            } else if a == 0.0 {
                let z0 = DecInterval::set_dec(I_ZERO, dec);
                let z1 = DecInterval::set_dec(I_ONE, dec);
                (z0, Some(z1))
            } else {
                let z = DecInterval::set_dec(I_ONE, dec);
                (z, None)
            }
        } else {
            // For x > 0, f is increasing in x and decreasing in y ≥ 0:
            // ∂f/∂x = y^2 / (x^2 + y^2)^(3/2) ≥ 0 and ∂f/∂y = -x y / (x^2 + y^2)^(3/2) ≤ 0.
            let inf = if a == 0.0 || d == f64::INFINITY {
                0.0
            } else {
                re_sign_point(a, d).inf()
            };
            let sup = if b == 0.0 {
                0.0
            } else if b == f64::INFINITY {
                1.0
            } else {
                re_sign_point(b, c).sup()
            };
            let z = DecInterval::set_dec(interval!(inf, sup).unwrap(), dec);
            (z, None)
        }
    });

    #[cfg(not(feature = "arb"))]
    pub fn re_ln(&self, rhs: &Self) -> Self {
        self.re_ln_impl(rhs, Interval::ln)
    }

    // f(x, y) = Re(ln(x + i y))
    //         = ln √(x^2 + y^2).
    impl_op!(re_ln_impl(x, y, ln: fn(Interval) -> Interval), {
        let dec = if x.contains(0.0) && y.contains(0.0) {
            Decoration::Trv
        } else {
            Decoration::Com
        }
        .min(x.decoration())
        .min(y.decoration());
        let z = ln_hypot(x.interval().unwrap(), y.interval().unwrap(), ln);
        DecInterval::set_dec(z, dec)
    });

    // f(x, y) = Re(1 / (x + i y))
    //         = x / (x^2 + y^2).
    //
    // Im(1 / (x + i y)) can be obtained as -f(y, x).
    impl_op_cut!(re_recip(x, y), {
        /// Returns an enclosure of x / (x^2 + y^2), or 0 if x or y is infinite.
        ///
        /// x^2 + y^2, which can overflow or underflow, is not computed.
        ///
        /// Precondition: y ≥ 0 and (x, y) ≠ (0, 0).
        fn re_recip_point(x: f64, y: f64) -> Interval {
            if x.is_infinite() || y.is_infinite() {
                I_ZERO
            } else if x.abs() >= y {
                // x / (x^2 + y^2) = 1 / (x + y (y / x)).
                let x = interval!(x, x).unwrap();
                let y = interval!(y, y).unwrap();
                let r = y / x;
                (x + y * r).recip()
            } else {
                // x / (x^2 + y^2) = (x / y) / (y + x (x / y)).
                let x = interval!(x, x).unwrap();
                let y = interval!(y, y).unwrap();
                let r = x / y;
                r / (y + x * r)
            }
        }

        /// Returns an upper bound of sup { x / (x^2 + y^2) | x ∈ [a, b], y ∈ [c, d], (x, y) ≠ (0, 0) },
        /// where `x` = [a, b] and `y` = [c, d].
        ///
        /// Precondition: c ≥ 0 and the set is nonempty.
        fn re_recip_sup(x: Interval, y: Interval) -> f64 {
            let a = x.inf();
            let b = x.sup();
            let c = y.inf();
            let d = y.sup();
            if b > 0.0 {
                // The supremum is taken over x > 0, where the function is decreasing in y.
                let a = a.max(0.0);
                if a == 0.0 && c == 0.0 {
                    // 1 / x → +∞ as x → +0.
                    f64::INFINITY
                } else {
                    // x / (x^2 + c^2) is increasing for x ≤ c and decreasing for x ≥ c.
                    re_recip_point(c.clamp(a, b), c).sup()
                }
            } else {
                // The function is increasing in y for x < 0.
                // x / (x^2 + d^2) is decreasing for x ≤ -d and increasing for x ≥ -d.
                if b <= -d {
                    re_recip_point(a, d).sup()
                } else if a >= -d {
                    re_recip_point(b, d).sup()
                } else {
                    re_recip_point(a, d).sup().max(re_recip_point(b, d).sup())
                }
            }
        }

        /// Returns an enclosure of { x / (x^2 + y^2) | x ∈ [a, b], y ∈ [c, d], (x, y) ≠ (0, 0) },
        /// where `x` = [a, b] and `y` = [c, d].
        ///
        /// Precondition: c ≥ 0 and the set is nonempty.
        fn re_recip_range(x: Interval, y: Interval) -> Interval {
            // f(-x, y) = -f(x, y).
            let inf = -re_recip_sup(-x, y);
            let sup = re_recip_sup(x, y);
            interval!(inf, sup).unwrap()
        }

        let y = y.abs();
        let dec = if x.contains(0.0) && y.contains(0.0) {
            Decoration::Trv
        } else {
            Decoration::Com
        }
        .min(x.decoration())
        .min(y.decoration());
        let x = x.interval().unwrap();
        let y = y.interval().unwrap();
        if x == I_ZERO && y == I_ZERO {
            (DecInterval::EMPTY, None)
        } else if x.inf() < 0.0 && x.sup() > 0.0 && y == I_ZERO {
            // f(x, 0) = 1 / x.
            let x0 = interval!(x.inf(), 0.0).unwrap();
            let x1 = interval!(0.0, x.sup()).unwrap();
            (
                DecInterval::set_dec(re_recip_range(x0, y), dec),
                Some(DecInterval::set_dec(re_recip_range(x1, y), dec)),
            )
        } else {
            (DecInterval::set_dec(re_recip_range(x, y), dec), None)
        }
    });

    impl_op_cut!(recip(x), {
        let a = x.inf();
        let b = x.sup();
        if a < 0.0 && b > 0.0 {
            let x0 = DecInterval::set_dec(interval!(a, 0.0).unwrap(), x.decoration());
            let x1 = DecInterval::set_dec(interval!(0.0, b).unwrap(), x.decoration());
            (x0.recip(), Some(x1.recip()))
        } else {
            (x.recip(), None)
        }
    });

    impl_op!(rootn(x, n: u32), {
        let dec = if n.is_multiple_of(2) && x.inf() < 0.0 {
            Decoration::Trv
        } else {
            x.decoration()
        };
        DecInterval::set_dec(rootn(x.interval().unwrap(), n), dec)
    });

    #[cfg(not(feature = "arb"))]
    impl_op!(sin(x), x.sin());

    // f(x) = | sin(x)/x  if x ≠ 0,
    //        | 1         otherwise.
    #[cfg(not(feature = "arb"))]
    impl_op!(sinc(x), {
        DecInterval::set_dec(sinc(x.interval().unwrap()), x.decoration())
    });

    #[cfg(not(feature = "arb"))]
    impl_op!(sinh(x), x.sinh());

    impl_op!(sqr(x), x.sqr());

    impl_op!(sqrt(x), x.sqrt());

    #[cfg(not(feature = "arb"))]
    pub fn tan(&self, site: Option<Site>) -> Self {
        self.tan_impl(site)
    }

    impl_op_cut!(tan_impl(x), {
        let a = x.inf();
        let b = x.sup();
        let q_nowrap = (x.interval().unwrap() / Interval::FRAC_PI_2).floor();
        let qa = q_nowrap.inf();
        let qb = q_nowrap.sup();
        let n = if a == b { 0.0 } else { qb - qa };
        let q = qa.rem_euclid(2.0);

        let cont =
            qb != f64::INFINITY && b <= (interval!(qb, qb).unwrap() * Interval::FRAC_PI_2).inf();
        if q == 0.0 && (n < 1.0 || n == 1.0 && cont) || q == 1.0 && (n < 2.0 || n == 2.0 && cont) {
            (x.tan(), None)
        } else if q == 0.0 && (n < 2.0 || n == 2.0 && cont)
            || q == 1.0 && (n < 3.0 || n == 3.0 && cont)
        {
            let dec = Decoration::Trv;
            let y0 = interval!(tan_rd(a), f64::INFINITY).unwrap();
            let y1 = interval!(f64::NEG_INFINITY, tan_ru(b)).unwrap();
            (
                DecInterval::set_dec(y0, dec),
                Some(DecInterval::set_dec(y1, dec)),
            )
        } else {
            (x.tan(), None)
        }
    });

    #[cfg(not(feature = "arb"))]
    impl_op!(tanh(x), x.tanh());

    // f(x) = | undefined  if x < 0 and `u.below_0` is `true` or x = 0 and `u.at_0` is `true`,
    //        | x          otherwise.
    impl_op!(undefined_for(x, u: UndefinedDomain), {
        let x = if u.below_0 && x.inf() < 0.0 {
            let x = x.interval().unwrap();
            DecInterval::set_dec(
                x.intersection(const_interval!(0.0, f64::INFINITY)),
                Decoration::Trv,
            )
        } else {
            x
        };
        if u.at_0 && x.contains(0.0) {
            if x.is_singleton() {
                // x = {0}.
                DecInterval::EMPTY
            } else {
                DecInterval::set_dec(x.interval().unwrap(), Decoration::Trv)
            }
        } else {
            x
        }
    });

    impl_op!(re_undef_at_0(re_x, im_x), {
        if re_x.contains(0.0) && im_x.contains(0.0) {
            if re_x.is_singleton() && im_x.is_singleton() {
                DecInterval::EMPTY
            } else {
                DecInterval::set_dec(re_x.interval().unwrap(), Decoration::Trv)
            }
        } else {
            let dec = re_x.decoration().min(im_x.decoration());
            DecInterval::set_dec(re_x.interval().unwrap(), dec)
        }
    });

    impl_op!(im_undef_at_0(re_x, im_x), {
        if re_x.contains(0.0) && im_x.contains(0.0) {
            if re_x.is_singleton() && im_x.is_singleton() {
                DecInterval::EMPTY
            } else {
                DecInterval::set_dec(im_x.interval().unwrap(), Decoration::Trv)
            }
        } else {
            let dec = re_x.decoration().min(im_x.decoration());
            DecInterval::set_dec(im_x.interval().unwrap(), dec)
        }
    });
}

macro_rules! impl_integer_op {
    ($op:ident) => {
        impl_op_cut!($op(x), {
            let y = x.$op();
            let a = y.inf();
            let b = y.sup();
            if b - a == 1.0 {
                let y0 = interval!(a, a).unwrap();
                let y1 = interval!(b, b).unwrap();
                (
                    DecInterval::set_dec(y0, y.decoration()),
                    Some(DecInterval::set_dec(y1, y.decoration())),
                )
            } else {
                (y, None)
            }
        });
    };
}

impl TupperIntervalSet {
    impl_integer_op!(ceil);
    impl_integer_op!(floor);
}

macro_rules! requires_arb {
    ($op:ident($x:ident $(,$y:ident)*)) => {
        #[cfg(not(feature = "arb"))]
        #[allow(unused_variables)]
        pub fn $op(&self $(,$y: &Self)*) -> Self {
            panic!(concat!(
                "function `",
                stringify!($op),
                "` is only available when the feature `arb` is enabled"
            ))
        }
    };

    ($op:ident($x:ident $(,$y:ident)*), site) => {
        #[cfg(not(feature = "arb"))]
        #[allow(unused_variables)]
        pub fn $op(&self $(,$y: &Self)*, site: Option<Site>) -> Self {
            panic!(concat!(
                "function `",
                stringify!($op),
                "` is only available when the feature `arb` is enabled"
            ))
        }
    };
}

impl TupperIntervalSet {
    requires_arb!(airy_ai(x));
    requires_arb!(airy_ai_prime(x));
    requires_arb!(airy_bi(x));
    requires_arb!(airy_bi_prime(x));
    requires_arb!(bessel_i(n, x));
    requires_arb!(bessel_j(n, x));
    requires_arb!(bessel_k(n, x));
    requires_arb!(bessel_y(n, x));
    requires_arb!(beta(a, b), site);
    requires_arb!(beta_inc(x, a, b));
    requires_arb!(beta_inc_regularized(x, a, b));
    requires_arb!(chi(x));
    requires_arb!(ci(x));
    requires_arb!(ei(x));
    requires_arb!(elliptic_e(x));
    requires_arb!(elliptic_e_inc(phi, m));
    requires_arb!(elliptic_f(phi, m));
    requires_arb!(elliptic_k(x));
    requires_arb!(elliptic_pi(n, m));
    requires_arb!(elliptic_pi_inc(n, phi, m));
    requires_arb!(erfi(x));
    requires_arb!(exp_integral_e(n, x));
    requires_arb!(fresnel_c(x));
    requires_arb!(fresnel_s(x));
    requires_arb!(gamma_inc(a, x));
    requires_arb!(gamma_inc_lower(a, x));
    requires_arb!(gamma_inc_lower_regularized(a, x));
    requires_arb!(gamma_inc_regularized(a, x));
    requires_arb!(im_sinc(re_x, im_x));
    requires_arb!(im_zeta(re_x, im_x));
    requires_arb!(inverse_erf(x));
    requires_arb!(inverse_erfc(x));
    requires_arb!(inverse_beta_inc_regularized(y, a, b));
    requires_arb!(inverse_gamma_inc_lower_regularized(a, y));
    requires_arb!(inverse_gamma_inc_regularized(a, y));
    requires_arb!(jacobi_cd(u, m), site);
    requires_arb!(jacobi_cn(u, m));
    requires_arb!(jacobi_cs(u, m), site);
    requires_arb!(jacobi_dc(u, m), site);
    requires_arb!(jacobi_dn(u, m));
    requires_arb!(jacobi_ds(u, m), site);
    requires_arb!(jacobi_sc(u, m), site);
    requires_arb!(jacobi_sd(u, m), site);
    requires_arb!(jacobi_sn(u, m));
    requires_arb!(lambert_w(k, x));
    requires_arb!(li(x));
    requires_arb!(ln_gamma(x));
    requires_arb!(polygamma(n, x), site);
    requires_arb!(polylog(n, x), site);
    requires_arb!(re_sinc(re_x, im_x));
    requires_arb!(re_zeta(re_x, im_x));
    requires_arb!(shi(x));
    requires_arb!(si(x));
    requires_arb!(zeta(x));
}

impl TupperIntervalSet {
    pub fn eq_zero(&self) -> DecSignSet {
        let mut ss = SignSet::empty();
        for x in self {
            let a = x.x.inf();
            let b = x.x.sup();
            if a < 0.0 {
                ss |= SignSet::NEG;
            }
            if a <= 0.0 && b >= 0.0 {
                ss |= SignSet::ZERO;
            }
            if b > 0.0 {
                ss |= SignSet::POS;
            }
        }

        DecSignSet(ss, self.decoration())
    }
}

macro_rules! impl_rel_op {
    ($op:ident, $map_neg:expr, $map_zero:expr, $map_pos:expr, $map_undef:expr) => {
        pub fn $op(&self) -> DecSignSet {
            fn bool_to_sign(b: bool) -> SignSet {
                if b {
                    SignSet::ZERO
                } else {
                    SignSet::POS
                }
            }

            let mut ss = SignSet::empty();
            for x in self {
                let a = x.x.inf();
                let b = x.x.sup();
                if a < 0.0 {
                    ss |= bool_to_sign($map_neg);
                }
                if a <= 0.0 && b >= 0.0 {
                    ss |= bool_to_sign($map_zero);
                }
                if b > 0.0 {
                    ss |= bool_to_sign($map_pos);
                }
            }
            if self.decoration() == Decoration::Trv {
                ss |= bool_to_sign($map_undef);
            }

            DecSignSet(ss, Decoration::Def)
        }
    };
}

impl TupperIntervalSet {
    impl_rel_op!(le_zero, true, true, false, false);
    impl_rel_op!(lt_zero, true, false, false, false);
}

// Copied from https://github.com/unageek/inari/blob/b398df0609ea96c28574f8b1acdabbc87cb7cf78/src/elementary.rs
macro_rules! mpfr_fn {
    ($mpfr_f:ident, $f_rd:ident, $f_ru:ident) => {
        fn $f_rd(x: f64) -> f64 {
            mpfr_fn!($mpfr_f(x, RNDD))
        }

        fn $f_ru(x: f64) -> f64 {
            mpfr_fn!($mpfr_f(x, RNDU))
        }
    };

    ($mpfr_f:ident($x:ident, $rnd:ident)) => {{
        let mut x = Float::with_val(f64::MANTISSA_DIGITS, $x);
        let rnd = mpfr::rnd_t::$rnd;
        unsafe {
            mpfr::$mpfr_f(x.as_raw_mut(), x.as_raw(), rnd);
            mpfr::get_d(x.as_raw(), rnd)
        }
    }};
}

macro_rules! mpfr_fn_ui {
    ($mpfr_f:ident, $f_rd:ident, $f_ru:ident) => {
        fn $f_rd(x: f64, y: u32) -> f64 {
            mpfr_fn_ui!($mpfr_f(x, y, RNDD))
        }

        fn $f_ru(x: f64, y: u32) -> f64 {
            mpfr_fn_ui!($mpfr_f(x, y, RNDU))
        }
    };

    ($mpfr_f:ident($x:ident, $y:ident, $rnd:ident)) => {{
        let mut x = Float::with_val(f64::MANTISSA_DIGITS, $x);
        let rnd = mpfr::rnd_t::$rnd;
        unsafe {
            mpfr::$mpfr_f(x.as_raw_mut(), x.as_raw(), $y.into(), rnd);
            mpfr::get_d(x.as_raw(), rnd)
        }
    }};
}

mpfr_fn!(cot, cot_rd, cot_ru);
#[cfg(not(feature = "arb"))]
mpfr_fn!(erf, erf_rd, erf_ru);
#[cfg(not(feature = "arb"))]
mpfr_fn!(erfc, erfc_rd, erfc_ru);
mpfr_fn!(gamma, gamma_rd, gamma_ru);
mpfr_fn_ui!(rootn_ui, rootn_rd, rootn_ru);
mpfr_fn!(sinpi, sinpi_rd, sinpi_ru);
mpfr_fn!(tan, tan_rd, tan_ru);

/// Returns an enclosure of ψ(`x`), or of its limit if `x` = +∞.
///
/// `x` must not be a pole or -∞.
#[cfg(not(feature = "arb"))]
pub(crate) fn digamma_point(x: f64) -> Interval {
    if x == f64::INFINITY {
        return const_interval!(f64::MAX, f64::INFINITY);
    }
    let mut y = Float::with_val(f64::MANTISSA_DIGITS, x);
    let (inf, sup) = unsafe {
        let ternary = mpfr::digamma(y.as_raw_mut(), y.as_raw(), mpfr::rnd_t::RNDD);
        let inf = mpfr::get_d(y.as_raw(), mpfr::rnd_t::RNDD);
        let sup = if ternary == 0 {
            mpfr::get_d(y.as_raw(), mpfr::rnd_t::RNDU)
        } else {
            inf.next_up()
        };
        (inf, sup)
    };
    interval!(inf, sup).unwrap()
}

/// Returns an enclosure of ψ^(n) over `x` for an even n ≥ 0, where ψ^(0) = ψ, given a function `f`
/// that returns an enclosure of ψ^(n)(t) for every t that is not a pole, or of its limit if t = +∞.
///
/// `x` must be nonempty.
pub(crate) fn polygamma_even(x: Interval, f: impl Fn(f64) -> Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    let ia = a.ceil();
    let ib = b.floor();
    if x.is_singleton() && a == ia && a <= 0.0 {
        // ∃i ∈ S : x = {i}, where S = {0, -1, …}.
        Interval::EMPTY
    } else if a < 0.0 && (a < ia && ia <= ib && ib < b || x.wid() >= 1.0) {
        // (∃i ∈ S : a < i < b) ∨ (a < 0 ∧ b - a ≥ 1).
        Interval::ENTIRE
    } else if x.is_singleton() {
        f(a)
    } else {
        let inf = if a == ia && a <= 0.0 {
            f64::NEG_INFINITY
        } else {
            f(a).inf()
        };
        let sup = if b == ib && b <= 0.0 {
            f64::INFINITY
        } else {
            f(b).sup()
        };
        interval!(inf, sup).unwrap()
    }
}

/// `x` must be nonempty.
#[cfg(not(feature = "arb"))]
pub(crate) fn erf(x: Interval) -> Interval {
    interval!(erf_rd(x.inf()), erf_ru(x.sup())).unwrap()
}

/// `x` must be nonempty.
#[cfg(not(feature = "arb"))]
pub(crate) fn erfc(x: Interval) -> Interval {
    interval!(erfc_rd(x.sup()), erfc_ru(x.inf())).unwrap()
}

// argmin_{x > 0} Γ(x), rounded down/up.
pub(crate) const GAMMA_ARGMIN_RD: f64 = 1.4616321449683622;
pub(crate) const GAMMA_ARGMIN_RU: f64 = 1.4616321449683625;

/// Returns an enclosure of Γ over `x` ⊆ [0, +∞], given a function that returns an enclosure
/// of Γ(t) for 0 < t < 171.6….
pub(crate) fn gamma_nonneg(x: Interval, gamma: impl Fn(f64) -> Interval) -> Interval {
    // min_{x > 0} Γ(x), rounded down.
    const MIN_RD: f64 = 0.8856031944108886;
    // The solution of Γ(x) = f64::MAX with x > 2, rounded up.
    const OVERFLOW_X_RU: f64 = 171.62437695630274;
    // Γ(x) → +∞ as x → 0⁺, and Γ(x) > f64::MAX for x ≥ OVERFLOW_X_RU.
    let at = |t: f64| {
        if t == 0.0 || t >= OVERFLOW_X_RU {
            const_interval!(f64::MAX, f64::INFINITY)
        } else {
            gamma(t)
        }
    };
    let a = x.inf();
    let b = x.sup();
    if a == b {
        at(a)
    } else if b <= GAMMA_ARGMIN_RD {
        // b < x0, where x0 = argmin_{x > 0} Γ(x).
        interval!(at(b).inf(), at(a).sup()).unwrap()
    } else if a >= GAMMA_ARGMIN_RU {
        // x0 < a.
        interval!(at(a).inf(), at(b).sup()).unwrap()
    } else {
        // a < x0 < b.
        interval!(MIN_RD, at(a).sup().max(at(b).sup())).unwrap()
    }
}

// 2^500 and 2^-500. Squares of numbers between them neither overflow nor underflow.
const SQR_SAFE_MAX: f64 = 3.273390607896142e150;
const SQR_SAFE_MIN: f64 = 3.054936363499605e-151;

/// Returns 2^`k`, where `k` must be -600, 0 or 600.
fn exp2_scale(k: i32) -> Interval {
    match k {
        -600 => const_interval!(2.409919865102884e-181, 2.409919865102884e-181),
        0 => const_interval!(1.0, 1.0),
        600 => const_interval!(4.149515568880993e180, 4.149515568880993e180),
        _ => panic!(),
    }
}

/// Returns `(s, k)`, where `s` is an enclosure of (x^2 + y^2) / 4^`k` that neither overflows
/// nor underflows, unless x = y = 0, and `k` is -600, 0 or 600.
///
/// `x` and `y` must be nonnegative and finite.
fn scaled_sum_of_squares(x: f64, y: f64) -> (Interval, i32) {
    let m = x.max(y);
    let k = if m > SQR_SAFE_MAX {
        600
    } else if m < SQR_SAFE_MIN {
        -600
    } else {
        0
    };
    let x = interval!(x, x).unwrap() * exp2_scale(-k);
    let y = interval!(y, y).unwrap() * exp2_scale(-k);
    (x.sqr() + y.sqr(), k)
}

/// Returns whether x^2 + y^2 neither overflows nor underflows where it matters
/// for x ∈ `x` and y ∈ `y`, which must be nonnegative.
fn sum_of_squares_is_safe(x: Interval, y: Interval) -> bool {
    let a = x.inf().max(y.inf());
    let b = x.sup().max(y.sup());
    (SQR_SAFE_MIN..=SQR_SAFE_MAX).contains(&b) && (a == 0.0 || a >= SQR_SAFE_MIN)
}

/// Returns an enclosure of { √(x^2 + y^2) | x ∈ `x`, y ∈ `y` }.
///
/// As opposed to `(x.sqr() + y.sqr()).sqrt()`, the bounds are tight
/// even where the squares overflow or underflow.
pub(crate) fn hypot(x: Interval, y: Interval) -> Interval {
    fn hypot_point(x: f64, y: f64) -> Interval {
        let (s, k) = scaled_sum_of_squares(x, y);
        s.sqrt() * exp2_scale(k)
    }

    if x.is_empty() || y.is_empty() {
        return Interval::EMPTY;
    }
    let x = x.abs();
    let y = y.abs();
    if sum_of_squares_is_safe(x, y) {
        (x.sqr() + y.sqr()).sqrt()
    } else {
        let inf = hypot_point(x.inf(), y.inf()).inf();
        let sup = if x.sup().max(y.sup()) == f64::INFINITY {
            f64::INFINITY
        } else {
            hypot_point(x.sup(), y.sup()).sup()
        };
        interval!(inf, sup).unwrap()
    }
}

/// Returns an enclosure of { ln √(x^2 + y^2) | x ∈ `x`, y ∈ `y`, (x, y) ≠ (0, 0) },
/// where `ln` must return an enclosure of the natural logarithm.
///
/// As opposed to `ln(x.sqr() + y.sqr()) / 2`, the bounds are tight
/// even where the squares overflow or underflow.
fn ln_hypot(x: Interval, y: Interval, ln: fn(Interval) -> Interval) -> Interval {
    let ln_hypot_point = |x: f64, y: f64| {
        // ln √(4^k s) = ln(s) / 2 + k ln(2).
        let (s, k) = scaled_sum_of_squares(x, y);
        ln(s) * const_interval!(0.5, 0.5) + Interval::LN_2 * interval!(k as f64, k as f64).unwrap()
    };

    if x.is_empty() || y.is_empty() {
        return Interval::EMPTY;
    }
    let x = x.abs();
    let y = y.abs();
    if sum_of_squares_is_safe(x, y) {
        ln(x.sqr() + y.sqr()) * const_interval!(0.5, 0.5)
    } else if x.sup().max(y.sup()) == 0.0 {
        Interval::EMPTY
    } else {
        let inf = if x.inf().max(y.inf()) == 0.0 {
            f64::NEG_INFINITY
        } else {
            ln_hypot_point(x.inf(), y.inf()).inf()
        };
        let sup = if x.sup().max(y.sup()) == f64::INFINITY {
            f64::INFINITY
        } else {
            ln_hypot_point(x.sup(), y.sup()).sup()
        };
        interval!(inf, sup).unwrap()
    }
}

/// `x` must be nonempty and `n` must be positive.
pub(crate) fn rootn(x: Interval, n: u32) -> Interval {
    let x = if n.is_multiple_of(2) {
        let x = x.intersection(const_interval!(0.0, f64::INFINITY));
        if x.is_empty() {
            return Interval::EMPTY;
        }
        x
    } else {
        x
    };
    match n {
        2 => x.sqrt(),
        3 => interval!(cbrt_directed(x.inf(), false), cbrt_directed(x.sup(), true)).unwrap(),
        4 => x.sqrt().sqrt(),
        _ => interval!(rootn_rd(x.inf(), n), rootn_ru(x.sup(), n)).unwrap(),
    }
}

/// Returns a lower bound (if `up` is `false`) or an upper bound (otherwise) of the cube root of `x`,
/// which is at most a few ulps away from the correctly rounded one.
fn cbrt_directed(x: f64, up: bool) -> f64 {
    if x < 0.0 {
        return -cbrt_directed(-x, !up);
    }
    if x == 0.0 || x == f64::INFINITY {
        return x;
    }
    // In this range, c, c^2 and c^3 are normal for c near the cube root of x.
    if (1e-270..=1e270).contains(&x) {
        let c = x.cbrt();
        if c * c * c == x && is_exact_cube(c, x) {
            return c;
        }
        // The candidates are verified, so the accuracy of `f64::cbrt` only affects the tightness.
        // fl(fl(c c) c) = c^3 (1 + δ), where (1 - u)^2 ≤ 1 + δ ≤ (1 + u)^2 and u = 2^-53.
        // Since the second neighbors of x satisfy x⁻⁻ ≤ x (1 - u)^2 and x⁺⁺ ≥ x (1 + u)^2,
        // fl(fl(c c) c) ≤ x⁻⁻ implies c^3 ≤ x, and fl(fl(c c) c) ≥ x⁺⁺ implies c^3 ≥ x.
        let step = if up { f64::next_up } else { f64::next_down };
        let bound = step(step(x));
        let mut c = c;
        for _ in 0..3 {
            let c3 = c * c * c;
            if up && c3 >= bound || !up && c3 <= bound {
                return c;
            }
            c = step(c);
        }
    }
    if up {
        rootn_ru(x, 3)
    } else {
        rootn_rd(x, 3)
    }
}

/// Returns `true` if c^3 = x. Both `c` and `x` must be positive and normal.
fn is_exact_cube(c: f64, x: f64) -> bool {
    /// Returns (m, e) such that x = m 2^e and m is odd.
    fn odd_significand(x: f64) -> (u64, i64) {
        let bits = x.to_bits();
        let m = (bits & ((1 << 52) - 1)) | (1 << 52);
        let e = (bits >> 52) as i64 - 1075;
        let tz = m.trailing_zeros();
        (m >> tz, e + tz as i64)
    }
    let (m, e) = odd_significand(c);
    let (n, f) = odd_significand(x);
    3 * e == f && m.checked_pow(3) == Some(n)
}

/// Returns an enclosure of sin(π [a, b]), where `k` must be an integer that satisfies
/// k ≤ a ≤ b ≤ k + 1.
fn sin_pi_unit(a: f64, b: f64, k: f64) -> Interval {
    // |sin(π x)| = sin(π r), where r = min(x - k, k + 1 - x) ∈ [0, 1/2] is computed exactly.
    let r = |x: f64| (x - k).min(k + 1.0 - x);
    let ra = r(a);
    let rb = r(b);
    let r0 = ra.min(rb);
    let r1 = ra.max(rb);
    // |sin(π x)| is concave on [k, k + 1] and attains the maximum at k + 1/2.
    // MPFR is slow at evaluating sin(π/2).
    let inf = if r0 == 0.5 { 1.0 } else { sinpi_rd(r0) };
    let sup = if a <= k + 0.5 && k + 0.5 <= b {
        1.0
    } else if r1 - r0 <= 1.0 / 32.0 {
        // To save an MPFR call, we use sin(π r1) ≤ s + c π d - s (π d)^2 / 2,
        // where s = sin(π r0), c = cos(π r0) and d = r1 - r0, which follows from Taylor's theorem
        // as sin(π r) is increasing on [0, 1/2]. The overestimation is less than 0.5% of d π c.
        let s = interval!(inf, inf.next_up()).unwrap();
        let c = (I_ONE - s.sqr()).sqrt();
        let pd = Interval::PI * (interval!(r1, r1).unwrap() - interval!(r0, r0).unwrap());
        (s + c * pd - s * pd.sqr() / const_interval!(2.0, 2.0))
            .sup()
            .min(1.0)
    } else {
        sinpi_ru(r1)
    };
    let y = interval!(inf, sup).unwrap();
    // sin(π x) has the sign of (-1)^k on [k, k + 1].
    if k % 2.0 == 0.0 {
        y
    } else {
        -y
    }
}

// argmin_{x > 0} sinc(x), rounded down.
const SINC_ARGMIN_RD: f64 = 4.493409457909063;
// min_{x > 0} sinc(x), rounded down.
pub(crate) const SINC_MIN_RD: f64 = -0.21723362821122166;
// The second smallest positive critical point of sinc, denoted by argmax2, rounded down.
const SINC_ARGMAX2_RD: f64 = 7.725251836937707;
// max_{x ≥ argmin} sinc(x) = sinc(argmax2), rounded up.
const SINC_MAX2_RU: f64 = 0.12837455352589916;

/// `x` must be nonempty.
#[cfg(not(feature = "arb"))]
pub(crate) fn sinc(x: Interval) -> Interval {
    sinc_with(x, sinc_point, |x| x.sin() / x, |x| (x.sin(), x.cos()))
}

/// `x` must be nonnegative and finite.
#[cfg(not(feature = "arb"))]
fn sinc_point(x: f64) -> Interval {
    if x == 0.0 {
        I_ONE
    } else if x <= 1.4901161193847656e-8 {
        // 1 - x^2/6 ≤ sinc(x) < 1, where x^2/6 < 2^-53 since x ≤ 2^-26.
        const_interval!(0.9999999999999999, 1.0)
    } else {
        let x = interval!(x, x).unwrap();
        x.sin() / x
    }
}

/// Returns an enclosure of sinc(x).
///
/// - `sinc_point(t)` must return an enclosure of sinc(t) for any nonnegative finite number t.
/// - `sinc_x(x)` must return an enclosure of sinc(x) for any bounded `x` that satisfies `x.inf() > 0`.
/// - `sin_cos(x)` must return enclosures of sin(x) and cos(x) for any bounded `x`.
///
/// `x` must be nonempty.
pub(crate) fn sinc_with(
    x: Interval,
    sinc_point: impl Fn(f64) -> Interval,
    sinc_x: impl Fn(Interval) -> Interval,
    sin_cos: impl Fn(Interval) -> (Interval, Interval),
) -> Interval {
    use std::f64::consts::PI;
    const RANGE: Interval = const_interval!(SINC_MIN_RD, SINC_MAX2_RU);
    let a = x.mig();
    let b = x.mag();
    if a == b {
        sinc_point(a)
    } else if a == 0.0 {
        if b <= SINC_ARGMIN_RD {
            // sinc is decreasing on [0, argmin].
            interval!(sinc_point(b).inf().max(SINC_MIN_RD), 1.0).unwrap()
        } else {
            const_interval!(SINC_MIN_RD, 1.0)
        }
    } else if b <= SINC_ARGMIN_RD {
        interval!(sinc_point(b).inf().max(SINC_MIN_RD), sinc_point(a).sup()).unwrap()
    } else if a <= SINC_ARGMIN_RD {
        // sinc is decreasing on [a, argmin] and increasing on [argmin, argmax2].
        let sup_b = if b <= SINC_ARGMAX2_RD {
            sinc_point(b).sup()
        } else {
            SINC_MAX2_RU
        };
        interval!(SINC_MIN_RD, sinc_point(a).sup().max(sup_b)).unwrap()
    } else {
        let x = interval!(a, b).unwrap();
        // `sinc_x` tends to give loose enclosures near the critical points of sinc,
        // which are x_k ≈ (k + 1/2)π - 1/((k + 1/2)π), k = 1, 2, ….
        let mid = x.mid();
        let c = ((mid / PI - 0.5).round() + 0.5) * PI;
        if b - a <= 0.0625 && (mid - (c - 1.0 / c)).abs() <= b - a + 1.0 / a {
            sinc_taylor(x, sin_cos)
        } else if b < f64::INFINITY {
            sinc_x(x)
        } else {
            // |sinc(x)| ≤ 1/x.
            let e = (I_ONE / interval!(a, a).unwrap()).sup();
            interval!(-e, e).unwrap()
        }
        .intersection(RANGE)
    }
}

/// Returns an enclosure of sinc(x) using the Taylor expansion at the midpoint of `x`.
///
/// `x` must be bounded and satisfy `x.inf() > 0`.
fn sinc_taylor(x: Interval, sin_cos: impl Fn(Interval) -> (Interval, Interval)) -> Interval {
    const ONE_HALF: Interval = const_interval!(0.5, 0.5);
    const SIX: Interval = const_interval!(6.0, 6.0);
    const TWO: Interval = const_interval!(2.0, 2.0);
    let mid = x.mid();
    let m = interval!(mid, mid).unwrap();
    let (sin_m, cos_m) = sin_cos(m);
    // sinc′(x) = (cos(x) - sinc(x))/x and sinc″(x) = -sinc(x) - 2sinc′(x)/x.
    let d0_m = sin_m / m;
    let d1_m = (cos_m - d0_m) / m;
    let d2_m = -d0_m - TWO * d1_m / m;
    // For x > 0, |sinc‴(x)| ≤ min(1/4, 2/x) holds since sinc‴(x) = ∫_0^1 t^3 sin(x t) dt
    // = -cos(x)/x + 3sin(x)/x^2 + 6cos(x)/x^3 - 6sin(x)/x^4.
    let a = x.inf();
    let k = (TWO / interval!(a, a).unwrap()).sup().min(0.25);
    let h = x - m;
    let r = h.mag();
    let r = interval!(r, r).unwrap();
    let e = (interval!(k, k).unwrap() * r.sqr() * r / SIX).sup();
    d0_m + d1_m * h + d2_m * h.sqr() * ONE_HALF + interval!(-e, e).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::{dec_interval, Decoration::*};
    use Ternary::*;

    macro_rules! i {
        ($a:expr) => {
            const_interval!($a, $a)
        };

        ($a:expr, $b:expr) => {
            const_interval!($a, $b)
        };
    }

    fn test1<F>(f: F, x: Interval, expected: (Vec<Interval>, Decoration), loose: bool)
    where
        F: Fn(&TupperIntervalSet) -> TupperIntervalSet,
    {
        let empty = TupperIntervalSet::new();
        let decs = [Com, Dac, Def, Trv];
        for &dx in &decs {
            let x = TupperIntervalSet::from(DecInterval::set_dec(x, dx));
            let y = {
                let mut y = f(&x);
                y.normalize(true);
                y
            };

            let y_exp = {
                let dy = expected.1.min(x.decoration());
                let mut y = expected
                    .0
                    .iter()
                    .map(|&y| TupperInterval::from(DecInterval::set_dec(y, dy)))
                    .chain((if loose { &y } else { &empty }).iter().copied())
                    .collect::<TupperIntervalSet>();
                y.normalize(true);
                y
            };

            assert_eq!(y, y_exp);
        }
    }

    fn test2<F>(f: F, x: Interval, y: Interval, expected: (Vec<Interval>, Decoration), loose: bool)
    where
        F: Fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet,
    {
        let empty = TupperIntervalSet::new();
        let decs = [Com, Dac, Def, Trv];
        for &dx in &decs {
            let x = TupperIntervalSet::from(DecInterval::set_dec(x, dx));
            for &dy in &decs {
                let y = TupperIntervalSet::from(DecInterval::set_dec(y, dy));
                let z = {
                    let mut z = f(&x, &y);
                    z.normalize(true);
                    z
                };

                let z_exp = {
                    let dz = expected.1.min(x.decoration()).min(y.decoration());
                    let mut z = expected
                        .0
                        .iter()
                        .map(|&z| TupperInterval::from(DecInterval::set_dec(z, dz)))
                        .chain((if loose { &z } else { &empty }).iter().copied())
                        .collect::<TupperIntervalSet>();
                    z.normalize(true);
                    z
                };

                assert_eq!(z, z_exp);
            }
        }
    }

    fn neg(x: (Vec<Interval>, Decoration)) -> (Vec<Interval>, Decoration) {
        (x.0.iter().map(|&x| -x).collect(), x.1)
    }

    macro_rules! test {
        ($f:expr, $x:expr, $expected:expr) => {
            test1($f, $x, $expected, false);
        };

        ($f:expr, $x:expr, @loose_for_arb $expected:expr) => {
            test1($f, $x, $expected, cfg!(feature = "arb"));
        };

        ($(@$af:ident)* $f:expr, @even $(@$ax:ident)* $x:expr, $(@$aexp:ident)* $expected:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$aexp)* $expected);
            test!($(@$af)* $f, $(@$ax)* -$x, $(@$aexp)* $expected);
        };

        ($(@$af:ident)* $f:expr, @odd $(@$ax:ident)* $x:expr, $(@$aexp:ident)* $expected:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$aexp)* $expected);
            test!($(@$af)* $f, $(@$ax)* -$x, $(@$aexp)* neg($expected));
        };

        ($f:expr, $x:expr, $y:expr, $expected:expr) => {
            test2($f, $x, $y, $expected, false);
        };

        ($f:expr, $x:expr, $y:expr, @loose_for_arb $expected:expr) => {
            test2($f, $x, $y, $expected, cfg!(feature = "arb"));
        };

        (@commut $(@$af:ident)* $f:expr, $(@$ax:ident)* $x:expr, $(@$ay:ident)* $y:expr, $(@$aexp:ident)* $expected:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $(@$aexp)* $expected);
            test!($(@$af)* $f, $(@$ax)* $y, $(@$ay)* $x, $(@$aexp)* $expected);
        };

        ($(@$af:ident)* $f:expr, @even $(@$ax:ident)* $x:expr, $(@$ay:ident)* $y:expr, $(@$aexp:ident)* $expected:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $(@$aexp)* $expected);
            test!($(@$af)* $f, $(@$ax)* -$x, $(@$ay)* $y, $(@$aexp)* $expected);
        };

        ($(@$af:ident)* $f:expr, @odd $(@$ax:ident)* $x:expr, $(@$ay:ident)* $y:expr, $(@$aexp:ident)* $expected:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $(@$aexp)* $expected);
            test!($(@$af)* $f, $(@$ax)* -$x, $(@$ay)* $y, $(@$aexp)* neg($expected));
        };

        ($(@$af:ident)* $f:expr, $(@$ax:ident)* $x:expr, @even $(@$ay:ident)* $y:expr, $(@$aexp:ident)* $expected:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $(@$aexp)* $expected);
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* -$y, $(@$aexp)* $expected);
        };

        ($(@$af:ident)* $f:expr, $(@$ax:ident)* $x:expr, @odd $(@$ay:ident)* $y:expr, $(@$aexp:ident)* $expected:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $(@$aexp)* $expected);
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* -$y, $(@$aexp)* neg($expected));
        };
    }

    fn test_boole_op<F>(f: F, x: Interval, t_expected: Ternary)
    where
        F: Fn(&TupperIntervalSet) -> TupperIntervalSet,
    {
        let decs = [Com, Dac, Def, Trv];
        for &dx in &decs {
            let x = TupperIntervalSet::from(DecInterval::set_dec(x, dx));
            let y = {
                let mut y = f(&x);
                y.normalize(true);
                y
            };

            let y_exp = {
                let mut y = match (dx, t_expected) {
                    (Trv, True) | (_, Uncertain) => vec![
                        TupperInterval::from(DecInterval::set_dec(I_ZERO, Def)),
                        TupperInterval::from(DecInterval::set_dec(I_ONE, Def)),
                    ]
                    .into_iter()
                    .collect(),
                    (_, False) => TupperIntervalSet::from(DI_ZERO),
                    (_, True) => TupperIntervalSet::from(DI_ONE),
                };
                y.normalize(true);
                y
            };

            assert_eq!(y, y_exp);
        }
    }

    #[test]
    fn atan2() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.atan2(y, None)
        }

        let y = i!(0.0);
        test!(f, y, i!(0.0), (vec![], Trv));
        test!(f, y, i!(-1.0, -0.5), (vec![Interval::PI], Dac));
        test!(f, y, i!(-1.0, 0.0), (vec![Interval::PI], Trv));
        test!(f, y, i!(0.5, 1.0), (vec![i!(0.0)], Com));
        test!(f, y, i!(0.0, 1.0), (vec![i!(0.0)], Trv));
        test!(f, y, i!(-1.0, 1.0), (vec![i!(0.0), Interval::PI], Trv));

        let y = i!(-1.0, -0.5);
        test!(f, y, i!(0.0), @loose_for_arb (vec![-Interval::FRAC_PI_2], Com));

        let y = i!(-1.0, 0.0);
        test!(
            f,
            y,
            i!(-1.0),
            (
                vec![
                    -Interval::PI.convex_hull(i!(3.0) * Interval::FRAC_PI_4),
                    Interval::PI,
                ],
                Def,
            )
        );
        test!(f, y, i!(0.0), (vec![-Interval::FRAC_PI_2], Trv));

        let y = i!(0.5, 1.0);
        test!(f, y, i!(0.0), @loose_for_arb (vec![Interval::FRAC_PI_2], Com));

        let y = i!(0.0, 1.0);
        test!(
            f,
            y,
            i!(-1.0),
            (
                vec![Interval::PI.convex_hull(i!(3.0) * Interval::FRAC_PI_4)],
                Dac,
            )
        );
        test!(f, y, i!(0.0), (vec![Interval::FRAC_PI_2], Trv));

        let y = i!(-1.0, 1.0);
        test!(
            f,
            y,
            i!(-1.0),
            (
                vec![
                    -Interval::PI.convex_hull(i!(3.0) * Interval::FRAC_PI_4),
                    Interval::PI.convex_hull(i!(3.0) * Interval::FRAC_PI_4),
                ],
                Def,
            )
        );
        test!(
            f,
            y,
            i!(0.0),
            (vec![-Interval::FRAC_PI_2, Interval::FRAC_PI_2], Trv)
        );
        test!(
            f,
            y,
            i!(1.0),
            @loose_for_arb (
                vec![(-Interval::FRAC_PI_4).convex_hull(Interval::FRAC_PI_4)],
                Com,
            )
        );
        test!(
            f,
            y,
            i!(-1.0, 0.0),
            (
                vec![
                    -Interval::FRAC_PI_2.convex_hull(Interval::PI),
                    Interval::FRAC_PI_2.convex_hull(Interval::PI),
                ],
                Trv,
            )
        );
        test!(
            f,
            y,
            i!(0.0, 1.0),
            (
                vec![(-Interval::FRAC_PI_2).convex_hull(Interval::FRAC_PI_2)],
                Trv,
            )
        );
        test!(
            f,
            y,
            i!(-1.0, 1.0),
            (vec![(-Interval::PI).convex_hull(Interval::PI)], Trv)
        );
    }

    #[test]
    fn boole_eq_zero() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.boole_eq_zero(None)
        }

        test_boole_op(f, Interval::EMPTY, False);
        test_boole_op(f, i!(-1.0), False);
        test_boole_op(f, i!(0.0), True);
        test_boole_op(f, i!(1.0), False);
        test_boole_op(f, i!(-1.0, 0.0), Uncertain);
        test_boole_op(f, i!(0.0, 1.0), Uncertain);
        test_boole_op(f, i!(-1.0, 1.0), Uncertain);
    }

    #[test]
    fn boole_le_zero() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.boole_le_zero(None)
        }

        test_boole_op(f, Interval::EMPTY, False);
        test_boole_op(f, i!(-1.0), True);
        test_boole_op(f, i!(0.0), True);
        test_boole_op(f, i!(1.0), False);
        test_boole_op(f, i!(-1.0, 0.0), True);
        test_boole_op(f, i!(0.0, 1.0), Uncertain);
        test_boole_op(f, i!(-1.0, 1.0), Uncertain);
    }

    #[test]
    fn boole_lt_zero() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.boole_lt_zero(None)
        }

        test_boole_op(f, Interval::EMPTY, False);
        test_boole_op(f, i!(-1.0), True);
        test_boole_op(f, i!(0.0), False);
        test_boole_op(f, i!(1.0), False);
        test_boole_op(f, i!(-1.0, 0.0), Uncertain);
        test_boole_op(f, i!(0.0, 1.0), False);
        test_boole_op(f, i!(-1.0, 1.0), Uncertain);

        // floor(x) < 0 over x ∈ [-1/2, 1/2] is decided on each branch, but not continuous.
        let x = [(i!(-1.0), 0), (i!(0.0), 1)]
            .into_iter()
            .map(|(x, b)| {
                TupperInterval::new(
                    DecInterval::set_dec(x, Def),
                    BranchMap::new().inserted(Site::new(0), Branch::new(b)),
                )
            })
            .collect::<TupperIntervalSet>();
        assert_eq!(f(&x).decoration(), Def);
    }

    #[test]
    fn ceil() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.ceil(None)
        }

        test!(f, i!(-1.5), (vec![i!(-1.0)], Com));
        test!(f, i!(-1.0), (vec![i!(-1.0)], Dac));
        test!(f, i!(-0.5), (vec![i!(0.0)], Com));
        test!(f, i!(0.0), (vec![i!(0.0)], Dac));
        test!(f, i!(0.5), (vec![i!(1.0)], Com));
        test!(f, i!(1.0), (vec![i!(1.0)], Dac));
        test!(f, i!(1.5), (vec![i!(2.0)], Com));

        test!(f, i!(-0.5, 0.5), (vec![i!(0.0), i!(1.0)], Def));
    }

    #[test]
    fn cot() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.cot(None)
        }

        test!(f, i!(0.0), (vec![], Trv));
        test!(f, i!(0.0, 1.0), @loose_for_arb (vec![i!(0.6420926159343306, f64::INFINITY)], Trv));
        test!(f, i!(-1.0, 0.0), @loose_for_arb (vec![i!(f64::NEG_INFINITY, -0.6420926159343306)], Trv));
        test!(
            f,
            i!(-1.0, 1.0),
            @loose_for_arb (
                vec![
                    i!(f64::NEG_INFINITY, -0.6420926159343306),
                    i!(0.6420926159343306, f64::INFINITY)
                ],
                Trv
            )
        );
        test!(
            f,
            i!(1.0, 2.0),
            @loose_for_arb (vec![i!(-0.45765755436028577, 0.6420926159343308)], Com)
        );
        test!(
            f,
            i!(2.0, 4.0),
            @loose_for_arb (
                vec![
                    i!(f64::NEG_INFINITY, -0.4576575543602857),
                    i!(0.8636911544506165, f64::INFINITY)
                ],
                Trv
            )
        );
        test!(f, i!(0.0, 4.0), (vec![Interval::ENTIRE], Trv));
    }

    #[test]
    fn digamma() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.digamma(None)
        }

        test!(f, i!(-3.0), (vec![], Trv));
        test!(f, i!(-2.0), (vec![], Trv));
        test!(f, i!(-1.0), (vec![], Trv));
        test!(f, i!(0.0), (vec![], Trv));
        test!(
            f,
            i!(1.0),
            (vec![i!(-0.5772156649015329, -0.5772156649015328)], Com)
        );
        test!(
            f,
            i!(-1.0000000000000002),
            @loose_for_arb (vec![i!(4503599627370496.0, 4503599627370497.0)], Com)
        );

        test!(
            f,
            i!(-1.75, -1.25),
            @loose_for_arb (vec![i!(-2.322691628614361, 3.714139120213528)], Com)
        );
        test!(
            f,
            i!(0.5, 2.0),
            (vec![i!(-1.9635100260214235, 0.4227843350984672)], Com)
        );
        test!(
            f,
            i!(0.5, f64::INFINITY),
            (vec![i!(-1.9635100260214235, f64::INFINITY)], Dac)
        );

        test!(
            f,
            i!(0.0, 0.5),
            (vec![i!(f64::NEG_INFINITY, -1.9635100260214233)], Trv)
        );
        test!(
            f,
            i!(0.0, 2.0),
            (vec![i!(f64::NEG_INFINITY, 0.4227843350984672)], Trv)
        );
        test!(
            f,
            i!(-1.0, -0.5),
            @loose_for_arb (vec![i!(f64::NEG_INFINITY, 3.648997397857653e-2)], Trv)
        );
        test!(
            f,
            i!(-1.5, -1.0),
            @loose_for_arb (vec![i!(0.7031566406452431, f64::INFINITY)], Trv)
        );
        test!(f, i!(-2.0, -1.0), (vec![Interval::ENTIRE], Trv));
        test!(f, i!(-0.5, f64::INFINITY), (vec![Interval::ENTIRE], Trv));

        test!(
            f,
            i!(-2.5, -1.5),
            (
                vec![
                    i!(-f64::INFINITY, 0.7031566406452432),
                    i!(1.103156640645243, f64::INFINITY),
                ],
                Trv,
            )
        );
        test!(
            f,
            i!(-1.5, -0.5),
            (
                vec![
                    i!(-f64::INFINITY, 3.648997397857653e-2),
                    i!(0.7031566406452431, f64::INFINITY),
                ],
                Trv,
            )
        );
        test!(
            f,
            i!(-0.5, 0.5),
            (
                vec![
                    i!(-f64::INFINITY, -1.9635100260214233),
                    i!(3.648997397857652e-2, f64::INFINITY),
                ],
                Trv,
            )
        );
    }

    #[test]
    fn div() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.div(y, None)
        }

        // x / 0
        let y = i!(0.0);
        test!(f, i!(-1.0, 1.0), y, (vec![], Trv));

        // x / 2
        let y = i!(2.0);
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, @odd i!(1.0), @odd y, (vec![i!(0.5)], Com));
        test!(f, @odd i!(0.0, 1.0), @odd y, (vec![i!(0.0, 0.5)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(-0.5, 0.5)], Com));

        // x / [0, 2]
        let y = i!(0.0, 2.0);
        test!(f, i!(0.0), y, (vec![i!(0.0)], Trv));
        test!(f, @odd i!(1.0), @odd y, (vec![i!(0.5, f64::INFINITY)], Trv));
        test!(f, @odd i!(0.0, 1.0), @odd y, (vec![i!(0.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-1.0, 1.0),
            y,
            (vec![i!(-f64::INFINITY, f64::INFINITY)], Trv)
        );

        // x / [-2, 2]
        let y = i!(-2.0, 2.0);
        test!(f, i!(0.0), y, (vec![i!(0.0)], Trv));
        test!(
            f,
            @odd i!(1.0),
            @odd y,
            (vec![i!(-f64::INFINITY, -0.5), i!(0.5, f64::INFINITY)], Trv)
        );
        test!(
            f,
            @odd i!(0.0, 1.0),
            @odd y,
            (vec![i!(-f64::INFINITY, f64::INFINITY)], Trv)
        );
        test!(
            f,
            i!(-1.0, 1.0),
            y,
            (vec![i!(-f64::INFINITY, f64::INFINITY)], Trv)
        );
    }

    #[test]
    fn floor() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.floor(None)
        }

        test!(f, i!(-1.5), (vec![i!(-2.0)], Com));
        test!(f, i!(-1.0), (vec![i!(-1.0)], Dac));
        test!(f, i!(-0.5), (vec![i!(-1.0)], Com));
        test!(f, i!(0.0), (vec![i!(0.0)], Dac));
        test!(f, i!(0.5), (vec![i!(0.0)], Com));
        test!(f, i!(1.0), (vec![i!(1.0)], Dac));
        test!(f, i!(1.5), (vec![i!(1.0)], Com));

        test!(f, i!(-0.5, 0.5), (vec![i!(-1.0), i!(0.0)], Def));
    }

    #[test]
    fn gamma() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.gamma(None)
        }

        test!(f, i!(-3.0), (vec![], Trv));
        test!(f, i!(-2.0), (vec![], Trv));
        test!(f, i!(-1.0), (vec![], Trv));
        test!(f, i!(0.0), (vec![], Trv));
        test!(f, i!(1.0), (vec![i!(1.0)], Com));
        test!(f, i!(2.0), (vec![i!(1.0)], Com));
        test!(f, i!(3.0), (vec![i!(2.0)], Com));
        test!(
            f,
            i!(30.0),
            @loose_for_arb (
                vec![interval!("[8.841761993739701954543616e30]").unwrap()],
                Com,
            )
        );

        let x = TupperIntervalSet::from(dec_interval!("[-2.0000000000000000001]").unwrap());
        assert!(f(&x).iter().all(|x| x.x.sup() < 0.0));
        let x = TupperIntervalSet::from(dec_interval!("[-1.9999999999999999999]").unwrap());
        assert!(f(&x).iter().all(|x| x.x.inf() > 0.0));
        let x = TupperIntervalSet::from(dec_interval!("[-1.0000000000000000001]").unwrap());
        assert!(f(&x).iter().all(|x| x.x.inf() > 0.0));
        let x = TupperIntervalSet::from(dec_interval!("[-0.99999999999999999999]").unwrap());
        assert!(f(&x).iter().all(|x| x.x.sup() < 0.0));
        let x = TupperIntervalSet::from(dec_interval!("[-1e-500]").unwrap());
        assert!(f(&x).iter().all(|x| x.x.sup() < 0.0));
        let x = TupperIntervalSet::from(dec_interval!("[1e-500]").unwrap());
        assert!(f(&x).iter().all(|x| x.x.inf() > 0.0));

        // Checks that Γ([a, b]) contains `inner` and is contained in `outer`.
        let check = |a: f64, b: f64, inner: Interval, outer: Interval, dec: Decoration| {
            let y = f(&TupperIntervalSet::from(DecInterval::new(
                interval!(a, b).unwrap(),
            )));
            let hull = y.iter().fold(Interval::EMPTY, |h, y| h.convex_hull(y.x));
            assert!(
                inner.subset(hull) && hull.subset(outer),
                "{a}, {b}: {hull:?}"
            );
            assert!(y.decoration() >= dec);
        };
        check(
            10.0,
            20.0,
            i!(362880.0, 1.21645100408832e17),
            i!(362879.9, 1.2164510040884e17),
            Com,
        );
        check(
            0.5,
            170.0,
            i!(0.88561, 4.269e304),
            i!(0.8856, 4.2691e304),
            Com,
        );
        check(
            1e-300,
            1.0,
            i!(1.0, 9.9e299),
            i!(0.9999999, 1.0001e300),
            Com,
        );
        check(-0.52, -0.5, i!(-3.5486, -3.5447), i!(-3.56, -3.54), Com);
        check(-5.9, -5.1, i!(0.0093246, 0.071367), i!(0.005, 0.0714), Com);
        check(-200.9, -200.1, Interval::EMPTY, i!(-1e-300, 1e-300), Dac);
        check(
            -4503599627370495.5,
            -4503599627370495.5,
            Interval::EMPTY,
            i!(0.0, 1e-300),
            Dac,
        );
        check(
            171.6243769563027,
            171.62437695630274,
            i!(1.7976931348623e308, f64::MAX),
            i!(1.79769313486222e308, f64::INFINITY),
            Dac,
        );
        check(
            1e300,
            f64::INFINITY,
            i!(f64::MAX),
            i!(f64::MAX, f64::INFINITY),
            Dac,
        );

        let x = sin_pi_unit(-0.52, -0.5, -1.0);
        assert!(i!(-1.0, -0.9980267284282716).subset(x) && x.subset(i!(-1.0, -0.998)));
        let x = sin_pi_unit(-5.6, -5.58, -6.0);
        assert!(i!(0.951056516295154, 0.968583161128631).subset(x) && x.subset(i!(0.951, 0.971)));
        assert_eq!(sin_pi_unit(-0.5, -0.5, -1.0), i!(-1.0));
        assert_eq!(sin_pi_unit(-1.0, -0.5, -1.0), i!(-1.0, 0.0));
        assert_eq!(
            sin_pi_unit(
                -4503599627370495.5,
                -4503599627370495.5,
                -4503599627370496.0
            ),
            i!(1.0)
        );
    }

    #[test]
    fn gcd() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.gcd(y, None)
        }

        test!(f, i!(0.0), i!(0.0), (vec![i!(0.0)], Dac));
        test!(@commut f, i!(0.0), @even i!(5.0), (vec![i!(5.0)], Dac));
        test!(@commut f, @even i!(7.5), @even i!(10.5), (vec![i!(1.5)], Dac));
        test!(@commut f, @even i!(15.0), @even i!(17.0), (vec![i!(1.0)], Dac));
        test!(@commut f, @even i!(15.0), @even i!(21.0), (vec![i!(3.0)], Dac));
        test!(@commut f, @even i!(15.0), @even i!(30.0), (vec![i!(15.0)], Dac));
        test!(
            @commut f,
            @even i!(1348500621.0),
            @even i!(18272779829.0),
            (vec![i!(150991.0)], Dac)
        );
        test!(
            @commut f,
            @even i!(4.0, 6.0),
            @even i!(5.0, 6.0),
            (vec![i!(0.0, 2.0), i!(4.0, 6.0)], Trv)
        );
    }

    #[test]
    fn hypot() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.hypot(y)
        }

        test!(f, i!(0.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(@commut f, @even i!(3.0), @even i!(4.0), (vec![i!(5.0)], Com));
        test!(@commut f, @even i!(1.0, 2.0), i!(0.0), (vec![i!(1.0, 2.0)], Com));
        test!(@commut f, i!(-3.0, 1.0), i!(-4.0, 2.0), (vec![i!(0.0, 5.0)], Com));
        test!(
            @commut f,
            i!(1.0, f64::INFINITY),
            i!(0.0),
            (vec![i!(1.0, f64::INFINITY)], Dac)
        );

        // The squares overflow or underflow; (3, 4, 5) × 2^±600.
        test!(
            @commut f,
            @even i!(1.2448546706642979e181),
            @even i!(1.6598062275523972e181),
            (vec![i!(2.0747577844404965e181)], Com)
        );
        test!(
            @commut f,
            @even i!(7.229759595308652e-181),
            @even i!(9.639679460411536e-181),
            (vec![i!(1.204959932551442e-180)], Com)
        );
        test!(
            @commut f,
            i!(7.229759595308652e-181, 1.2448546706642979e181),
            i!(9.639679460411536e-181, 1.6598062275523972e181),
            (vec![i!(1.204959932551442e-180, 2.0747577844404965e181)], Com)
        );
        test!(
            @commut f,
            @even i!(0.0, 7.229759595308652e-181),
            @even i!(0.0, 9.639679460411536e-181),
            (vec![i!(0.0, 1.204959932551442e-180)], Com)
        );

        // The result overflows.
        test!(
            @commut f,
            @even i!(f64::MAX),
            @even i!(f64::MAX),
            (vec![i!(f64::MAX, f64::INFINITY)], Dac)
        );
    }

    #[test]
    fn if_then_else() {
        fn test(x: Interval, t: Interval, f: Interval, expected: (Vec<Interval>, Decoration)) {
            let decs = [Com, Dac, Def, Trv];
            let x = TupperIntervalSet::from(DecInterval::new(x));
            let cond = x.boole_eq_zero(None);
            for &dt in &decs {
                let t = TupperIntervalSet::from(DecInterval::set_dec(t, dt));
                for &df in &decs {
                    let f = TupperIntervalSet::from(DecInterval::set_dec(f, df));
                    let y = {
                        let mut y = cond.if_then_else(&t, &f);
                        y.normalize(true);
                        y
                    };

                    let y_exp = {
                        let dy = expected.1.min(if cond.to_f64() == Some(0.0) {
                            f.decoration()
                        } else if cond.to_f64() == Some(1.0) {
                            t.decoration()
                        } else {
                            t.decoration().min(f.decoration())
                        });
                        let mut y = expected
                            .0
                            .iter()
                            .map(|&y| TupperInterval::from(DecInterval::set_dec(y, dy)))
                            .collect::<TupperIntervalSet>();
                        y.normalize(true);
                        y
                    };

                    assert_eq!(y, y_exp);
                }
            }
        }

        // True cases
        let x = i!(0.0);
        test(x, i!(2.0), i!(3.0), (vec![i!(2.0)], Com));
        test(x, Interval::EMPTY, i!(3.0), (vec![], Trv));
        test(x, i!(2.0), Interval::EMPTY, (vec![i!(2.0)], Com));

        // False cases
        let x = i!(1.0);
        test(x, i!(2.0), i!(3.0), (vec![i!(3.0)], Com));
        test(x, Interval::EMPTY, i!(3.0), (vec![i!(3.0)], Com));
        test(x, i!(2.0), Interval::EMPTY, (vec![], Trv));

        // Uncertain cases
        let x = i!(0.0, 1.0);
        test(x, i!(2.0), i!(3.0), (vec![i!(2.0), i!(3.0)], Def));
        test(x, Interval::EMPTY, i!(3.0), (vec![i!(3.0)], Trv));
        test(x, i!(2.0), Interval::EMPTY, (vec![i!(2.0)], Trv));
    }

    #[test]
    fn intersect() {
        fn set(xs: &[Interval], d: Decoration) -> TupperIntervalSet {
            let mut xs = xs
                .iter()
                .map(|&x| TupperInterval::from(DecInterval::set_dec(x, d)))
                .collect::<TupperIntervalSet>();
            xs.normalize(true);
            xs
        }

        // Each interval is on the given branch of the same site.
        fn branched(xs: &[(Interval, u8)], d: Decoration) -> TupperIntervalSet {
            let mut xs = xs
                .iter()
                .map(|&(x, b)| {
                    TupperInterval::new(
                        DecInterval::set_dec(x, d),
                        BranchMap::new().inserted(Site::new(0), Branch::new(b)),
                    )
                })
                .collect::<TupperIntervalSet>();
            xs.normalize(true);
            xs
        }

        fn test(x: TupperIntervalSet, y: TupperIntervalSet, expected: TupperIntervalSet) {
            for (x, y) in [(&x, &y), (&y, &x)] {
                let mut z = x.intersect(y);
                z.normalize(true);
                assert_eq!(z, expected);
            }
        }

        test(
            set(&[i!(0.0, 2.0)], Com),
            set(&[i!(1.0, 3.0)], Com),
            set(&[i!(1.0, 2.0)], Com),
        );
        // The stronger decoration is taken.
        test(
            set(&[i!(0.0, 2.0)], Trv),
            set(&[i!(1.0, 3.0)], Dac),
            set(&[i!(1.0, 2.0)], Dac),
        );
        // The image of a continuous function is an interval.
        test(
            set(&[i!(f64::NEG_INFINITY, -1.0), i!(1.0, f64::INFINITY)], Trv),
            set(&[i!(-2.0, 2.0)], Com),
            set(&[i!(-2.0, 2.0)], Com),
        );
        test(
            set(&[i!(-2.0, 2.0)], Dac),
            branched(&[(i!(-3.0, -1.0), 0), (i!(1.0, 3.0), 1)], Def),
            set(&[i!(-2.0, 2.0)], Dac),
        );
        // Intervals on different branches are kept apart, as the function can jump between them.
        test(
            branched(&[(i!(0.0, 2.0), 0), (i!(3.0, 5.0), 1)], Dac),
            branched(&[(i!(1.0, 4.0), 0), (i!(2.0, 6.0), 1)], Dac),
            branched(&[(i!(1.0, 2.0), 0), (i!(3.0, 5.0), 1)], Dac),
        );
        test(
            set(&[i!(0.0, 1.0)], Com),
            set(&[i!(1.0, 2.0)], Com),
            set(&[i!(1.0)], Com),
        );
    }

    #[test]
    fn lcm() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.lcm(y, None)
        }

        test!(f, i!(0.0), i!(0.0), (vec![i!(0.0)], Dac));
        test!(@commut f, i!(0.0), @even i!(5.0), (vec![i!(0.0)], Dac));
        test!(@commut f, @even i!(1.5), @even i!(2.5), (vec![i!(7.5)], Dac));
        test!(@commut f, @even i!(3.0), @even i!(5.0), (vec![i!(15.0)], Dac));
    }

    #[test]
    fn modulo() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.modulo(y, None)
        }

        let y = i!(-3.0);
        test!(f, i!(-1.0), y, (vec![i!(-1.0)], Com));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Dac));
        test!(f, i!(1.0), y, (vec![i!(-2.0)], Com));
        test!(
            f,
            i!(-1.0, 1.0),
            y,
            (vec![i!(-3.0, -2.0), i!(-1.0, 0.0)], Def)
        );

        let y = i!(0.0);
        test!(f, i!(-1.0, 1.0), y, (vec![], Trv));

        let y = i!(3.0);
        test!(f, i!(-1.0), y, (vec![i!(2.0)], Com));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Dac));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(0.0, 1.0), i!(2.0, 3.0)], Def));

        let y = i!(-2.5, -1.5);
        test!(f, i!(-2.0), y, (vec![i!(-2.0), i!(-0.5, 0.0)], Def));
        // NOTE: This is not the tightest enclosure,
        // which is {2} mod ([-2.5, -2] ∪ (-2, -1.5]) = [-0.5, 0] ∪ (-2, -1].
        test!(f, i!(2.0), y, (vec![i!(-2.5, -1.0), i!(-0.5, 0.0)], Def));

        let y = i!(1.5, 2.5);
        // NOTE: This is not the tightest enclosure,
        // which is {-2} mod ([1.5, 2) ∪ [2, 2.5]) = [1, 2) ∪ [0, 0.5].
        test!(f, i!(-2.0), y, (vec![i!(0.0, 0.5), i!(1.0, 2.5)], Def));
        test!(f, i!(2.0), y, (vec![i!(0.0, 0.5), i!(2.0)], Def));

        let y = i!(-3.0, 3.0);
        test!(f, i!(0.0), y, (vec![i!(0.0)], Trv));
        test!(f, i!(-3.0, 3.0), y, (vec![i!(-3.0, 3.0)], Trv));
    }

    #[test]
    fn modulo_centered() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.modulo_centered(y, None)
        }

        let y = i!(-3.0);
        test!(f, i!(-1.5), y, (vec![i!(1.5)], Dac));
        test!(f, i!(-1.0), y, (vec![i!(-1.0)], Com));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(1.5), y, (vec![i!(1.5)], Dac));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(-1.0, 1.0)], Com));
        test!(f, i!(1.0, 1.5), y, (vec![i!(1.0, 1.5)], Dac));
        test!(
            f,
            i!(1.0, 2.0),
            y,
            (vec![i!(-1.5, -1.0), i!(1.0, 1.5)], Def)
        );

        let y = i!(0.0);
        test!(f, i!(-1.0, 1.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![], Trv));

        let y = i!(3.0);
        test!(f, i!(-1.5), y, (vec![i!(-1.5)], Dac));
        test!(f, i!(-1.0), y, (vec![i!(-1.0)], Com));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(1.5), y, (vec![i!(-1.5)], Dac));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(-1.0, 1.0)], Com));
        test!(f, i!(1.0, 1.5), y, (vec![i!(-1.5), i!(1.0, 1.5)], Def));
        test!(
            f,
            i!(1.0, 2.0),
            y,
            (vec![i!(-1.5, -1.0), i!(1.0, 1.5)], Def)
        );
        test!(f, i!(1.0, f64::INFINITY), @even y, (vec![i!(-1.5, 1.5)], Def));

        let y = i!(1.5, 2.5);
        test!(f, @odd i!(2.0), @even y, (vec![i!(-0.5, 0.5)], Com));
        // NOTE: This is not the tightest enclosure,
        // which is modulo_centered({1}, [1.5, 2] ∪ (2, 2.5]) = [-1, -0.5] ∪ {1}.
        test!(f, @odd i!(1.0), @even y, (vec![i!(-1.25, -0.5), i!(1.0)], Def));

        // `y` is not a singleton, but ⌊x / y + 1/2⌋ is.
        test!(f, i!(-1.0), i!(46080.0, 46336.0), (vec![i!(-1.0)], Com));
        test!(
            f,
            i!(-1.0),
            i!(46080.0, f64::INFINITY),
            (vec![i!(-1.0)], Dac)
        );
        test!(
            f,
            i!(1.0, 1.01),
            i!(100.0, 200.0),
            (vec![i!(1.0, 1.01)], Com)
        );

        let y = i!(-3.0, 3.0);
        test!(f, i!(0.0), y, (vec![i!(0.0)], Trv));
        test!(f, i!(-3.0, 3.0), y, (vec![i!(-1.5, 1.5)], Trv));
    }

    #[test]
    fn pow() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.pow(y, None)
        }

        // x^-3
        let y = i!(-3.0);
        test!(f, i!(-1.0), y, (vec![i!(-1.0)], Dac));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(-f64::INFINITY, -1.0)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-1.0, 1.0),
            y,
            (vec![i!(-f64::INFINITY, -1.0), i!(1.0, f64::INFINITY)], Trv)
        );
        test!(
            f,
            i!(-3.0, -2.0),
            y,
            @loose_for_arb (vec![interval!("[-1/8, -1/27]").unwrap()], Dac)
        );
        test!(
            f,
            i!(2.0, 3.0),
            y,
            @loose_for_arb (vec![interval!("[1/27, 1/8]").unwrap()], Com)
        );

        // x^-2
        let y = i!(-2.0);
        test!(f, i!(-1.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-3.0, -2.0),
            y,
            @loose_for_arb (vec![interval!("[1/9, 1/4]").unwrap()], Dac)
        );
        test!(
            f,
            i!(2.0, 3.0),
            y,
            @loose_for_arb (vec![interval!("[1/9, 1/4]").unwrap()], Com)
        );

        // x^(-1/2)
        let y = i!(-0.5);
        test!(f, i!(-1.0), y, (vec![], Trv));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(4.0, 9.0),
            y,
            @loose_for_arb (vec![interval!("[1/3, 1/2]").unwrap()], Com)
        );

        // x^0
        let y = i!(0.0);
        test!(f, i!(-1.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(1.0)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0)], Trv));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(1.0)], Trv));
        test!(f, i!(-3.0, -2.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(2.0, 3.0), y, (vec![i!(1.0)], Com));

        // x^(1/2)
        let y = i!(0.5);
        test!(f, i!(-1.0), y, (vec![], Trv));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(0.0)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(4.0, 9.0), y, @loose_for_arb (vec![i!(2.0, 3.0)], Com));

        // x^2
        let y = i!(2.0);
        test!(f, i!(-1.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(0.0, 1.0)], Dac));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(0.0, 1.0)], Dac));
        test!(f, i!(-3.0, -2.0), y, (vec![i!(4.0, 9.0)], Dac));
        test!(f, i!(2.0, 3.0), y, @loose_for_arb (vec![i!(4.0, 9.0)], Com));

        // x^3
        let y = i!(3.0);
        test!(f, i!(-1.0), y, (vec![i!(-1.0)], Dac));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(-1.0, 0.0)], Dac));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(-1.0, 1.0)], Dac));
        test!(f, i!(-3.0, -2.0), y, (vec![i!(-27.0, -8.0)], Dac));
        test!(f, i!(2.0, 3.0), y, @loose_for_arb (vec![i!(8.0, 27.0)], Com));

        // x^e (or any inexact positive number)
        let y = Interval::E;
        test!(f, i!(-1.0), y, (vec![], Trv));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(0.0)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(0.0, 1.0)], Trv));

        // x^-e (or any inexact negative number)
        let y = -Interval::E;
        test!(f, i!(-1.0), y, (vec![], Trv));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));

        // 0^y
        let x = i!(0.0);
        test!(f, x, i!(-1.0), (vec![], Trv));
        test!(f, x, i!(0.0), (vec![], Trv));
        test!(f, x, i!(1.0), (vec![i!(0.0)], Com));
        test!(f, x, i!(-1.0, 0.0), (vec![], Trv));
        test!(f, x, i!(0.0, 1.0), (vec![i!(0.0)], Trv));
        test!(f, x, i!(-1.0, 1.0), (vec![i!(0.0)], Trv));

        // Others
        let x = i!(0.0, 1.0);
        test!(f, x, i!(-1.0, 0.0), (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, x, i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, x, i!(-1.0, 1.0), (vec![i!(0.0, f64::INFINITY)], Trv));
    }

    #[test]
    fn pow_rational() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.pow_rational(y, None)
        }

        // x^-3
        let y = i!(-3.0);
        test!(f, i!(-1.0), y, (vec![i!(-1.0)], Dac));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(-f64::INFINITY, -1.0)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-1.0, 1.0),
            y,
            (vec![i!(-f64::INFINITY, -1.0), i!(1.0, f64::INFINITY)], Trv)
        );
        test!(
            f,
            i!(-3.0, -2.0),
            y,
            @loose_for_arb (vec![interval!("[-1/8, -1/27]").unwrap()], Dac)
        );
        test!(
            f,
            i!(2.0, 3.0),
            y,
            @loose_for_arb (vec![interval!("[1/27, 1/8]").unwrap()], Com)
        );

        // x^-2
        let y = i!(-2.0);
        test!(f, i!(-1.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-3.0, -2.0),
            y,
            @loose_for_arb (vec![interval!("[1/9, 1/4]").unwrap()], Dac)
        );
        test!(
            f,
            i!(2.0, 3.0),
            y,
            @loose_for_arb (vec![interval!("[1/9, 1/4]").unwrap()], Com)
        );

        // x^(-1/2)
        let y = i!(-0.5);
        test!(f, i!(-1.0), y, (vec![], Trv));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(4.0, 9.0),
            y,
            @loose_for_arb (vec![interval!("[1/3, 1/2]").unwrap()], Com)
        );

        // x^0
        let y = i!(0.0);
        test!(f, i!(-1.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(1.0)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0)], Trv));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(1.0)], Trv));
        test!(f, i!(-3.0, -2.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(2.0, 3.0), y, (vec![i!(1.0)], Com));

        // x^(1/2)
        let y = i!(0.5);
        test!(f, i!(-1.0), y, (vec![], Trv));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(0.0)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(4.0, 9.0), y, @loose_for_arb (vec![i!(2.0, 3.0)], Com));

        // x^2
        let y = i!(2.0);
        test!(f, i!(-1.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(0.0, 1.0)], Dac));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(0.0, 1.0)], Dac));
        test!(f, i!(-3.0, -2.0), y, (vec![i!(4.0, 9.0)], Dac));
        test!(f, i!(2.0, 3.0), y, @loose_for_arb (vec![i!(4.0, 9.0)], Com));

        // x^3
        let y = i!(3.0);
        test!(f, i!(-1.0), y, (vec![i!(-1.0)], Dac));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(-1.0, 0.0)], Dac));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(-1.0, 1.0)], Dac));
        test!(f, i!(-3.0, -2.0), y, @loose_for_arb (vec![i!(-27.0, -8.0)], Dac));
        test!(f, i!(2.0, 3.0), y, @loose_for_arb (vec![i!(8.0, 27.0)], Com));

        // x^e (or any inexact positive number)
        let y = Interval::E;
        test!(f, i!(-1.0), y, (vec![i!(-1.0), i!(1.0)], Trv));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Com));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(-1.0, 1.0)], Trv));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(-1.0, 1.0)], Trv));

        // x^-e (or any inexact negative number)
        let y = -Interval::E;
        test!(f, i!(-1.0), y, (vec![i!(-1.0), i!(1.0)], Trv));
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Com));
        test!(
            f,
            i!(-1.0, 0.0),
            y,
            (vec![i!(-f64::INFINITY, -1.0), i!(1.0, f64::INFINITY)], Trv)
        );
        test!(f, i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-1.0, 1.0),
            y,
            (vec![i!(-f64::INFINITY, -1.0), i!(1.0, f64::INFINITY)], Trv)
        );

        // 0^y
        let x = i!(0.0);
        test!(f, x, i!(-1.0), (vec![], Trv));
        test!(f, x, i!(0.0), (vec![], Trv));
        test!(f, x, i!(1.0), (vec![i!(0.0)], Com));
        test!(f, x, i!(-1.0, 0.0), (vec![], Trv));
        test!(f, x, i!(0.0, 1.0), (vec![i!(0.0)], Trv));
        test!(f, x, i!(-1.0, 1.0), (vec![i!(0.0)], Trv));

        // Others
        let x = i!(0.0, 1.0);
        test!(f, x, i!(-1.0, 0.0), (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, x, i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, x, i!(-1.0, 1.0), (vec![i!(0.0, f64::INFINITY)], Trv));
    }

    #[test]
    fn pown() {
        fn pown(x: &TupperIntervalSet, n: i32) -> TupperIntervalSet {
            x.pown(n, None)
        }

        // x^-2
        let f = |x: &_| pown(x, -2);
        test!(f, i!(0.0), (vec![], Trv));
        test!(f, @even i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @even i!(0.0, 1.0), (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(f, i!(-1.0, 1.0), (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            @even i!(2.0, 3.0),
            (vec![interval!("[1/9, 1/4]").unwrap()], Com)
        );

        // x^-1
        let f = |x: &_| pown(x, -1);
        test!(f, i!(0.0), (vec![], Trv));
        test!(f, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-1.0, 1.0),
            (vec![i!(-f64::INFINITY, -1.0), i!(1.0, f64::INFINITY)], Trv)
        );
        test!(
            f,
            @odd i!(2.0, 3.0),
            (vec![interval!("[1/3, 1/2]").unwrap()], Com)
        );

        // x^0
        let f = |x: &_| pown(x, 0);
        test!(f, i!(0.0), (vec![], Trv));
        test!(f, @even i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @even i!(0.0, 1.0), (vec![i!(1.0)], Trv));
        test!(f, i!(-1.0, 1.0), (vec![i!(1.0)], Trv));
        test!(f, @even i!(2.0, 3.0), (vec![i!(1.0)], Com));

        // x^2
        let f = |x: &_| pown(x, 2);
        test!(f, i!(0.0), (vec![i!(0.0)], Com));
        test!(f, @even i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @even i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), (vec![i!(0.0, 1.0)], Com));
        test!(f, @even i!(2.0, 3.0), (vec![i!(4.0, 9.0)], Com));

        // x^3
        let f = |x: &_| pown(x, 3);
        test!(f, i!(0.0), (vec![i!(0.0)], Com));
        test!(f, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Com));
        test!(f, @odd i!(2.0, 3.0), (vec![i!(8.0, 27.0)], Com));
    }

    #[test]
    fn re_sign_nonnegative() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.re_sign_nonnegative(y, None)
        }

        let y = i!(0.0);
        test!(f, i!(-1.0), y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Dac));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0), i!(1.0)], Def));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(0.0), i!(1.0)], Def));

        let y = i!(1.0);
        test!(f, i!(-1.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(1.0), @even y, (vec![i!(0.7071067811865475, 0.7071067811865477)], Dac));
        test!(f, i!(-1.0, 0.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0, 1.0), @even y, (vec![i!(0.0, 0.7071067811865477)], Dac));
        test!(f, i!(-1.0, 1.0), @even y, (vec![i!(0.0, 0.7071067811865477)], Dac));

        let y = i!(0.0, 1.0);
        test!(f, i!(-1.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(1.0), @even y, (vec![i!(0.7071067811865475, 1.0)], Dac));
        test!(f, i!(-1.0, 0.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0, 1.0), @even y, (vec![i!(0.0, 1.0)], Def));
        test!(f, i!(-1.0, 1.0), @even y, (vec![i!(0.0, 1.0)], Def));
    }

    #[test]
    fn re_ln() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.re_ln(y)
        }

        test!(f, i!(0.0), i!(0.0), (vec![], Trv));
        test!(@commut f, @even i!(1.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(
            @commut f,
            @even i!(0.0, 1.0),
            @even i!(0.0, 1.0),
            (vec![i!(f64::NEG_INFINITY, 0.3465735902799727)], Trv)
        );
        test!(
            @commut f,
            i!(1.0, f64::INFINITY),
            i!(0.0),
            (vec![i!(0.0, f64::INFINITY)], Dac)
        );

        // The squares overflow or underflow; (3, 4, 5) × 2^±600.
        for (x, y, expected) in [
            (
                1.2448546706642979e181,
                1.6598062275523972e181,
                417.49774624840126,
            ),
            (
                7.229759595308652e-181,
                9.639679460411536e-181,
                -414.2788704235331,
            ),
        ] {
            let x = TupperIntervalSet::from(DecInterval::new(interval!(x, x).unwrap()));
            let y = TupperIntervalSet::from(DecInterval::new(interval!(y, y).unwrap()));
            let z = x.re_ln(&y);
            assert_eq!(z.decoration(), Com);
            assert_eq!(z.iter().count(), 1);
            let z = z.iter().next().unwrap().x;
            assert!(
                (z.mid() - expected).abs() < 1e-12 && z.wid() < 1e-12,
                "{z:?}"
            );
        }
    }

    #[test]
    fn re_recip() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.re_recip(y, None)
        }

        let y = i!(0.0);
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, @odd i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, @odd i!(1.0, 2.0), y, (vec![i!(0.5, 1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-1.0, 1.0),
            y,
            (
                vec![i!(f64::NEG_INFINITY, -1.0), i!(1.0, f64::INFINITY)],
                Trv
            )
        );

        let y = i!(1.0);
        test!(f, i!(0.0), @even y, (vec![i!(0.0)], Com));
        test!(f, @odd i!(1.0), @even y, (vec![i!(0.5)], Com));
        test!(f, i!(-1.0, 1.0), @even y, (vec![i!(-0.5, 0.5)], Com));
        test!(f, @odd i!(1.0, f64::INFINITY), @even y, (vec![i!(0.0, 0.5)], Com));
        test!(f, i!(f64::NEG_INFINITY, f64::INFINITY), @even y, (vec![i!(-0.5, 0.5)], Com));

        let y = i!(1.0, 2.0);
        test!(f, @odd i!(1.0, 2.0), @even y, (vec![i!(0.19999999999999998, 0.5)], Com));

        let y = i!(1.0, f64::INFINITY);
        test!(f, @odd i!(1.0), @even y, (vec![i!(0.0, 0.5)], Com));

        let y = i!(-1.0, 1.0);
        test!(f, i!(0.0), y, (vec![i!(0.0)], Trv));
        test!(f, @odd i!(0.0, 2.0), y, (vec![i!(0.0, f64::INFINITY)], Trv));
        test!(f, @odd i!(1.0, 2.0), y, (vec![i!(0.39999999999999997, 1.0)], Com));
        test!(
            f,
            i!(f64::NEG_INFINITY, f64::INFINITY),
            i!(f64::NEG_INFINITY, f64::INFINITY),
            (vec![i!(f64::NEG_INFINITY, f64::INFINITY)], Trv)
        );
    }

    #[test]
    fn recip() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.recip(None)
        }

        test!(f, i!(0.0), (vec![], Trv));
        test!(f, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-1.0, 1.0),
            (vec![i!(-f64::INFINITY, -1.0), i!(1.0, f64::INFINITY)], Trv)
        );
        test!(
            f,
            @odd i!(2.0, 3.0),
            (vec![interval!("[1/3, 1/2]").unwrap()], Com)
        );
    }

    #[test]
    fn rootn() {
        fn rootn(x: &TupperIntervalSet, n: u32) -> TupperIntervalSet {
            x.rootn(n)
        }

        // x^1/2
        let f = |x: &_| rootn(x, 2);
        test!(f, i!(-1.0), (vec![], Trv));
        test!(f, i!(0.0), (vec![i!(0.0)], Com));
        test!(f, i!(1.0), (vec![i!(1.0)], Com));
        test!(f, i!(-1.0, 0.0), (vec![i!(0.0)], Trv));
        test!(f, i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(4.0, 9.0), (vec![i!(2.0, 3.0)], Com));

        // x^1/3
        let f = |x: &_| rootn(x, 3);
        test!(f, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Com));
        test!(f, @odd i!(8.0, 27.0), (vec![i!(2.0, 3.0)], Com));
    }

    #[test]
    fn sinc_constants() {
        let argmin = interval!("[4.493409457909064175307880927276]").unwrap();
        let min = interval!("[-0.2172336282112216574082793255625]").unwrap();
        let argmax2 = interval!("[7.725251836937707164195068933063]").unwrap();
        let max2 = interval!("[0.1283745535258991366930307782339]").unwrap();
        assert_eq!(SINC_ARGMIN_RD, argmin.inf());
        assert_eq!(SINC_MIN_RD, min.inf());
        assert_eq!(SINC_ARGMAX2_RD, argmax2.inf());
        assert_eq!(SINC_MAX2_RU, max2.sup());
    }

    #[test]
    fn sinc_enclosure() {
        const INF: f64 = f64::INFINITY;
        // (x, the range of sinc over x, the maximum allowed overestimation)
        let cases = [
            (i!(0.0), "[1]", 0.0),
            (i!(-0.0, 0.0), "[1]", 0.0),
            (i!(5e-324), "[1]", 1.2e-16),
            (i!(0.0, 1.0), "[0.8414709848078965066525023, 1]", 1e-15),
            (i!(-2.0, 1.0), "[0.4546487134128408476980099, 1]", 1e-15),
            (i!(-1e-3, 2e-3), "[0.9999993333334666666539405, 1]", 1e-15),
            (i!(0.0, 4.0), "[-0.1892006238269820628431598, 1]", 1e-15),
            (i!(-5.0, 3.0), "[-0.2172336282112216574082793, 1]", 1e-15),
            (
                i!(1e-3, 2e-3),
                "[0.9999993333334666666539405, 0.9999998333333416666664613]",
                1e-15,
            ),
            (
                i!(1e-8, 1e-7),
                "[0.9999999999999983333333333, 0.9999999999999999833333333]",
                1e-15,
            ),
            (
                i!(1.0, 2.0),
                "[0.4546487134128408476980099, 0.8414709848078965066525023]",
                1e-15,
            ),
            (
                i!(-2.0, -1.0),
                "[0.4546487134128408476980099, 0.8414709848078965066525023]",
                1e-15,
            ),
            (
                i!(2.41, 31.69),
                "[-0.2172336282112216574082793, 0.2772014910441871035470803]",
                1e-15,
            ),
            (
                i!(4.0, 5.0),
                "[-0.2172336282112216574082793, -0.1892006238269820628431598]",
                1e-15,
            ),
            (
                i!(4.49, 4.5),
                "[-0.2172336282112216574082793, -0.2172289150366882345309189]",
                1e-15,
            ),
            (
                i!(5.0, 6.0),
                "[-0.1917848549326276937786309, -0.04656924969982097880192591]",
                1e-8,
            ),
            (
                i!(7.725, 7.7253),
                "[0.1283745494549352819326623, 0.1283745535258991366930308]",
                1e-12,
            ),
            (
                i!(10.0, 20.0),
                "[-0.09132520282305767214484313, 0.07091345945046215261004402]",
                0.03,
            ),
            (
                i!(100.0, 100.001),
                "[-0.005063656411097587936565576, -0.005054980142182451318280173]",
                1e-10,
            ),
            (
                i!(1.0, INF),
                "[-0.2172336282112216574082793, 0.8414709848078965066525023]",
                1e-15,
            ),
            (
                i!(1e-8, INF),
                "[-0.2172336282112216574082793, 0.9999999999999999833333333]",
                1e-15,
            ),
            (
                i!(5.0, INF),
                "[-0.1917848549326276937786309, 0.1283745535258991366930308]",
                0.03,
            ),
            (i!(-INF, INF), "[-0.2172336282112216574082793, 1]", 1e-15),
        ];
        for (x, y_exp, tol) in cases {
            let ys = TupperIntervalSet::from(DecInterval::new(x)).sinc();
            assert!(ys.decoration() >= Dac);
            let y = ys
                .iter()
                .map(|y| y.x)
                .fold(Interval::EMPTY, Interval::convex_hull);
            let y_exp = interval!(y_exp).unwrap();
            assert!(y_exp.subset(y), "{x:?}: {y:?} ⊉ {y_exp:?}");
            assert!(
                y.inf() >= y_exp.inf() - tol && y.sup() <= y_exp.sup() + tol,
                "{x:?}: {y:?} is too loose"
            );
        }
    }

    #[test]
    fn undefined_for_at_0() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.undefined_for(UndefinedDomain::AT_0)
        }

        test!(f, i!(0.0), (vec![], Trv));
        test!(f, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Trv));
    }

    #[test]
    fn re_undef_at_0() {
        fn f(re_x: &TupperIntervalSet, im_x: &TupperIntervalSet) -> TupperIntervalSet {
            re_x.re_undef_at_0(im_x)
        }

        let im_x = i!(0.0);
        test!(f, i!(0.0), im_x, (vec![], Trv));
        test!(f, @odd i!(1.0), im_x, (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), im_x, (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(-1.0, 1.0), im_x, (vec![i!(-1.0, 1.0)], Trv));

        let im_x = i!(1.0);
        test!(f, i!(0.0), @even im_x, (vec![i!(0.0)], Com));
        test!(f, @odd i!(1.0), @even im_x, (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), @even im_x, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), @even im_x, (vec![i!(-1.0, 1.0)], Com));

        let im_x = i!(0.0, 1.0);
        test!(f, i!(0.0), @even im_x, (vec![i!(0.0)], Trv));
        test!(f, @odd i!(1.0), @even im_x, (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), @even im_x, (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(-1.0, 1.0), @even im_x, (vec![i!(-1.0, 1.0)], Trv));

        let im_x = i!(-1.0, 1.0);
        test!(f, i!(0.0), im_x, (vec![i!(0.0)], Trv));
        test!(f, @odd i!(1.0), im_x, (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), im_x, (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(-1.0, 1.0), im_x, (vec![i!(-1.0, 1.0)], Trv));
    }

    #[test]
    fn im_undef_at_0() {
        fn f(re_x: &TupperIntervalSet, im_x: &TupperIntervalSet) -> TupperIntervalSet {
            re_x.im_undef_at_0(im_x)
        }

        let re_x = i!(0.0);
        test!(f, re_x, i!(0.0), (vec![], Trv));
        test!(f, re_x, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, re_x, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, re_x, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Trv));

        let re_x = i!(1.0);
        test!(f, @even re_x, i!(0.0), (vec![i!(0.0)], Com));
        test!(f, @even re_x, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @even re_x, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Com));
        test!(f, @even re_x, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Com));

        let re_x = i!(0.0, 1.0);
        test!(f, @even re_x, i!(0.0), (vec![i!(0.0)], Trv));
        test!(f, @even re_x, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @even re_x, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, @even re_x, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Trv));

        let re_x = i!(-1.0, 1.0);
        test!(f, re_x, i!(0.0), (vec![i!(0.0)], Trv));
        test!(f, re_x, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, re_x, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, re_x, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Trv));
    }

    #[test]
    fn ops_sanity() {
        // Check that operations do not panic due to invalid construction of an interval.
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
            |x: &_| -x,
            TupperIntervalSet::abs,
            TupperIntervalSet::acos,
            TupperIntervalSet::acosh,
            TupperIntervalSet::asin,
            TupperIntervalSet::asinh,
            TupperIntervalSet::atan,
            TupperIntervalSet::atanh,
            TupperIntervalSet::cos,
            TupperIntervalSet::cosh,
            TupperIntervalSet::erf,
            TupperIntervalSet::erfc,
            TupperIntervalSet::exp,
            TupperIntervalSet::ln,
            TupperIntervalSet::sin,
            TupperIntervalSet::sinc,
            TupperIntervalSet::sinh,
            TupperIntervalSet::sqr,
            TupperIntervalSet::sqrt,
            TupperIntervalSet::tanh,
            |x: &TupperIntervalSet| x.undefined_for(UndefinedDomain::AT_0),
            |x: &TupperIntervalSet| x.undefined_for(UndefinedDomain::BELOW_0),
            |x: &TupperIntervalSet| {
                x.undefined_for(UndefinedDomain::AT_0 | UndefinedDomain::BELOW_0)
            },
        ];
        for f in &fs {
            for x in &xs {
                f(x);
            }
        }

        let fs = [
            TupperIntervalSet::boole_eq_zero,
            TupperIntervalSet::boole_le_zero,
            TupperIntervalSet::boole_lt_zero,
            TupperIntervalSet::ceil,
            TupperIntervalSet::cot,
            TupperIntervalSet::digamma,
            TupperIntervalSet::floor,
            TupperIntervalSet::gamma,
            TupperIntervalSet::recip,
            TupperIntervalSet::tan,
        ];
        for f in &fs {
            for x in &xs {
                f(x, None);
            }
        }

        let fs = [
            |x: &_, y: &_| x + y,
            |x: &_, y: &_| x - y,
            |x: &_, y: &_| x * y,
            TupperIntervalSet::hypot,
            TupperIntervalSet::im_undef_at_0,
            TupperIntervalSet::intersect,
            TupperIntervalSet::max,
            TupperIntervalSet::min,
            TupperIntervalSet::re_ln,
            TupperIntervalSet::re_undef_at_0,
        ];
        for f in &fs {
            for x in &xs {
                for y in &xs {
                    f(x, y);
                }
            }
        }

        let fs = [
            TupperIntervalSet::atan2,
            TupperIntervalSet::div,
            TupperIntervalSet::gcd,
            TupperIntervalSet::lcm,
            TupperIntervalSet::log,
            TupperIntervalSet::modulo,
            TupperIntervalSet::modulo_centered,
            TupperIntervalSet::pow,
            TupperIntervalSet::pow_rational,
            TupperIntervalSet::re_recip,
            TupperIntervalSet::re_sign_nonnegative,
        ];
        for f in &fs {
            for x in &xs {
                for y in &xs {
                    f(x, y, None);
                }
            }
        }

        let fs = [TupperIntervalSet::mul_add];
        for f in &fs {
            for x in &xs {
                for y in &xs {
                    for z in &xs {
                        f(x, y, z);
                    }
                }
            }
        }

        let ns = [-3, -2, -1, 0, 1, 2, 3];
        for x in &xs {
            for n in &ns {
                x.pown(*n, None);
            }
        }

        let ns = [1, 2, 3, 4, 5];
        for x in &xs {
            for n in &ns {
                x.rootn(*n);
            }
        }

        let fs = [
            TupperIntervalSet::ranked_max,
            TupperIntervalSet::ranked_min,
            TupperIntervalSet::root,
        ];
        let ns = [
            TupperIntervalSet::from(const_dec_interval!(1.0, 1.0)),
            TupperIntervalSet::from(const_dec_interval!(2.0, 2.0)),
            TupperIntervalSet::from(const_dec_interval!(3.0, 3.0)),
        ];
        for f in &fs {
            for x in &xs {
                for y in &xs {
                    for z in &xs {
                        for n in &ns {
                            f(&[x, y, z], n, None);
                        }
                        for n in &xs {
                            f(&[x, y, z], n, None);
                        }
                    }
                }
            }
        }
    }

    fn on_branch(b: u8) -> BranchMap {
        BranchMap::new().inserted(Site::new(0), Branch::new(b))
    }

    fn set_on_branch(x: Interval, d: Decoration, b: u8) -> TupperIntervalSet {
        TupperInterval::new(DecInterval::set_dec(x, d), on_branch(b)).into()
    }

    type BooleOp = fn(&TupperIntervalSet, Option<Site>) -> TupperIntervalSet;

    #[test]
    fn boole_undefined_on_other_branch() {
        // Each `x` is undefined on branch 0 and satisfies the relation on branch 1,
        // whereas `y` is 0 on branch 0 and undefined on branch 1.
        // Thus, boole(x) + y is 0 on branch 0.
        let y = set_on_branch(i!(0.0), Trv, 0);
        let ops: [(BooleOp, Interval); 3] = [
            (TupperIntervalSet::boole_eq_zero, i!(0.0)),
            (TupperIntervalSet::boole_le_zero, i!(-1.0)),
            (TupperIntervalSet::boole_lt_zero, i!(-1.0)),
        ];
        for (op, x) in ops {
            let x = set_on_branch(x, Trv, 1);
            for site in [None, Some(Site::new(1))] {
                let z = &op(&x, site) + &y;
                assert!(z.iter().any(|z| z.x == I_ZERO));
            }
        }

        // x1 = 0 only on branch 1 and x2 = 0 only on branch 0, so (x1 = 0 ∧ x2 = 0) is false.
        let x1 = set_on_branch(i!(0.0), Trv, 1);
        let x2 = set_on_branch(i!(0.0), Trv, 0);
        let cond = x1.boole_eq_zero(None).min(&x2.boole_eq_zero(None));
        let t = TupperIntervalSet::from(const_dec_interval!(1.0, 1.0));
        let f = TupperIntervalSet::from(const_dec_interval!(2.0, 2.0));
        let z = cond.if_then_else(&t, &f);
        assert!(!z.is_empty() && z.iter().all(|z| z.x == i!(2.0)));
        assert_eq!(z.decoration(), Def);
    }

    #[test]
    fn boole_merged_into_unit_interval() {
        // The 18 resulting intervals on distinct branches are merged into [0, 1].
        let x = (0..9)
            .map(|i| {
                TupperInterval::new(
                    DecInterval::set_dec(i!(-1.0, 1.0), Trv),
                    BranchMap::new().inserted(Site::new(i), Branch::new(0)),
                )
            })
            .collect::<TupperIntervalSet>();
        let ops: [BooleOp; 3] = [
            TupperIntervalSet::boole_eq_zero,
            TupperIntervalSet::boole_le_zero,
            TupperIntervalSet::boole_lt_zero,
        ];
        for op in ops {
            let y = op(&x, None);
            assert!(y.iter().any(|y| y.x.contains(1.0)));
            assert_eq!(y.decoration(), Def);
        }
    }

    #[test]
    fn if_then_else_undefined_on_selected_branch() {
        // `f` is selected on branch 0, where it is undefined.
        let cond = [(I_ZERO, 0), (I_ONE, 1)]
            .into_iter()
            .map(|(x, b)| TupperInterval::new(DecInterval::set_dec(x, Def), on_branch(b)))
            .collect::<TupperIntervalSet>();
        let t = TupperIntervalSet::from(const_dec_interval!(7.0, 7.0));
        let f = set_on_branch(i!(7.0), Trv, 1);
        assert_eq!(cond.if_then_else(&t, &f).decoration(), Trv);
    }

    #[test]
    fn gcd_singletons() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.gcd(y, None)
        }

        let s = |a: f64| interval!(a, a).unwrap();
        // x / y is not representable.
        test!(
            @commut f,
            @even s(2f64.powi(60) + 1024.0),
            @even i!(3.0),
            (vec![i!(1.0)], Dac)
        );
        test!(
            @commut f,
            @even s(f64::MAX),
            @even s(5e-324),
            (vec![s(5e-324)], Dac)
        );
        // x / y is rounded up to an integer.
        test!(
            @commut f,
            @even s(3.0 + 2f64.powi(-51)),
            @even s(1.0 + 2f64.powi(-52)),
            (vec![s(2f64.powi(-52))], Dac)
        );
    }

    #[test]
    fn lcm_bounds() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.lcm(y, None)
        }

        // lcm(x, y) ≥ max(|x|, |y|).
        test!(
            @commut f,
            @even i!(2.0, 3.0),
            @even i!(5.0, 7.0),
            (vec![i!(5.0, f64::INFINITY)], Trv)
        );

        let s = |a: f64| interval!(a, a).unwrap();
        let x = s(3.0 + 2f64.powi(-51));
        let y = s(1.0 + 2f64.powi(-52));
        test!(
            @commut f,
            @even x,
            @even y,
            (vec![x * y / s(2f64.powi(-52))], Dac)
        );
    }

    #[test]
    fn modulo_singletons_and_rounding() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.modulo(y, None)
        }

        let s = |a: f64| interval!(a, a).unwrap();
        // x / y is not representable.
        let x = s(2f64.powi(60) + 1024.0);
        test!(f, x, i!(3.0), (vec![i!(2.0)], Com));
        test!(f, x, i!(-3.0), (vec![i!(-1.0)], Com));
        test!(
            f,
            s(-1e-300),
            i!(1.0),
            (vec![interval!(1.0 - f64::EPSILON / 2.0, 1.0).unwrap()], Com)
        );

        // x / y < 3, but the computed sup of x / y is 3.
        let y = s(1.0 + 2f64.powi(-52));
        test!(f, s(3.0 + 2f64.powi(-51)), y, (vec![i!(1.0)], Com));
        test!(
            f,
            interval!(2.5, 3.0 + 2f64.powi(-51)).unwrap(),
            y,
            (vec![interval!(0.5 - 2f64.powi(-51), 1.0).unwrap()], Dac)
        );
    }

    #[test]
    fn modulo_centered_singletons_and_rounding() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.modulo_centered(y, None)
        }

        let s = |a: f64| interval!(a, a).unwrap();
        // x / y is not representable.
        let x = s(2f64.powi(60) + 1024.0);
        test!(f, @odd x, @even i!(3.0), (vec![i!(-1.0)], Com));
        // The results are exact.
        test!(f, s(-1e-300), i!(1.0), (vec![s(-1e-300)], Com));
        test!(
            f,
            @odd i!(1.0),
            @even s(1.0 + 2f64.powi(-52)),
            (vec![s(-2f64.powi(-52))], Com)
        );

        // x / y + 1/2 < 3, but the computed sup of x / y + 1/2 is 3.
        let y = s(1.0 + 2f64.powi(-52));
        test!(f, s(2.5 + 2f64.powi(-51)), y, (vec![i!(0.5)], Com));
        test!(
            f,
            @odd interval!(2.0, 2.5 + 2f64.powi(-51)).unwrap(),
            @even y,
            (vec![interval!(-2f64.powi(-51), 0.5).unwrap()], Dac)
        );
    }

    fn branch_set(xs: &[(Interval, BranchMap, Decoration)]) -> TupperIntervalSet {
        let mut xs = xs
            .iter()
            .map(|&(x, g, d)| TupperInterval::new(DecInterval::set_dec(x, d), g))
            .collect::<TupperIntervalSet>();
        xs.normalize(true);
        xs
    }

    #[test]
    fn abs_merges_overlapping_results() {
        let g0 = BranchMap::new();
        let g1 = BranchMap::new().inserted(Site::new(0), Branch::new(0));

        let x = branch_set(&[(i!(-2.0, -1.0), g0, Com), (i!(1.0, 2.0), g0, Com)]);
        let mut y = x.abs();
        assert_eq!(y.len(), 1);
        y.normalize(true);
        assert_eq!(y, branch_set(&[(i!(1.0, 2.0), g0, Com)]));

        // Intervals with different branch maps are not merged.
        let x = branch_set(&[(i!(-2.0, -1.0), g0, Com), (i!(1.0, 2.0), g1, Com)]);
        let mut y = x.abs();
        y.normalize(true);
        assert_eq!(
            y,
            branch_set(&[(i!(1.0, 2.0), g0, Com), (i!(1.0, 2.0), g1, Com)])
        );
    }

    #[test]
    fn ranked_min_max() {
        type F = fn(&[&TupperIntervalSet], &TupperIntervalSet, Option<Site>) -> TupperIntervalSet;
        let min: F = TupperIntervalSet::ranked_min;
        let max: F = TupperIntervalSet::ranked_max;
        let g0 = BranchMap::new();
        let s = Site::new(0);
        let s0 = g0.inserted(s, Branch::new(0));
        let s1 = g0.inserted(s, Branch::new(1));

        let test = |f: F,
                    xs: &[&TupperIntervalSet],
                    n: &TupperIntervalSet,
                    site: Option<Site>,
                    expected: (Vec<(Interval, BranchMap)>, Decoration)| {
            let mut y = f(xs, n, site);
            y.normalize(true);
            let y_exp = branch_set(
                &expected
                    .0
                    .iter()
                    .map(|&(y, g)| (y, g, expected.1))
                    .collect::<Vec<_>>(),
            );
            assert_eq!(y, y_exp);
        };
        let n = |n: Interval| TupperIntervalSet::from(DecInterval::new(n));
        let set = |x: Interval| TupperIntervalSet::from(DecInterval::new(x));

        // The ranks are mutually disjoint: [1, 2] < [3, 4] < [5, 6].
        let (a, b, c) = (set(i!(1.0, 2.0)), set(i!(5.0, 6.0)), set(i!(3.0, 4.0)));
        let xs = &[&a, &b, &c];

        test(min, xs, &n(i!(1.0)), None, (vec![(i!(1.0, 2.0), g0)], Dac));
        test(min, xs, &n(i!(2.0)), None, (vec![(i!(3.0, 4.0), g0)], Dac));
        test(min, xs, &n(i!(3.0)), None, (vec![(i!(5.0, 6.0), g0)], Dac));
        test(max, xs, &n(i!(1.0)), None, (vec![(i!(5.0, 6.0), g0)], Dac));
        test(max, xs, &n(i!(2.0)), None, (vec![(i!(3.0, 4.0), g0)], Dac));
        test(max, xs, &n(i!(3.0)), None, (vec![(i!(1.0, 2.0), g0)], Dac));

        // The function is undefined on the branch where the rank is invalid.
        let n_branched = branch_set(&[(i!(0.0), s0, Dac), (i!(1.0), s1, Dac)]);
        test(min, xs, &n_branched, None, (vec![(i!(1.0, 2.0), s1)], Trv));
        test(max, xs, &n_branched, None, (vec![(i!(5.0, 6.0), s1)], Trv));

        // Two ranks.
        test(
            min,
            xs,
            &n(i!(1.0, 2.0)),
            None,
            (vec![(i!(1.0, 2.0), g0), (i!(3.0, 4.0), g0)], Trv),
        );
        test(
            max,
            xs,
            &n(i!(1.0, 2.0)),
            None,
            (vec![(i!(5.0, 6.0), g0), (i!(3.0, 4.0), g0)], Trv),
        );
        test(
            min,
            xs,
            &n(i!(1.0, 2.0)),
            Some(s),
            (vec![(i!(1.0, 2.0), s0), (i!(3.0, 4.0), s1)], Trv),
        );
        test(
            max,
            xs,
            &n(i!(1.0, 2.0)),
            Some(s),
            (vec![(i!(5.0, 6.0), s0), (i!(3.0, 4.0), s1)], Trv),
        );
        test(
            max,
            xs,
            &n(i!(2.0, 3.0)),
            Some(s),
            (vec![(i!(3.0, 4.0), s0), (i!(1.0, 2.0), s1)], Trv),
        );

        // Three or more ranks.
        let all = vec![(i!(1.0, 2.0), g0), (i!(3.0, 4.0), g0), (i!(5.0, 6.0), g0)];
        for f in [min, max] {
            test(f, xs, &n(i!(1.0, 3.0)), Some(s), (all.clone(), Trv));
            test(f, xs, &n(Interval::ENTIRE), Some(s), (all.clone(), Trv));
        }

        // Non-integer or out-of-range ranks.
        test(
            min,
            xs,
            &n(i!(0.5, 1.5)),
            None,
            (vec![(i!(1.0, 2.0), g0)], Trv),
        );
        test(
            max,
            xs,
            &n(i!(0.5, 1.5)),
            None,
            (vec![(i!(5.0, 6.0), g0)], Trv),
        );
        let n_3_inf = n(interval!(3.0, f64::INFINITY).unwrap());
        test(min, xs, &n_3_inf, None, (vec![(i!(5.0, 6.0), g0)], Trv));
        test(max, xs, &n_3_inf, None, (vec![(i!(1.0, 2.0), g0)], Trv));
        for f in [min, max] {
            for k in [
                i!(-1.0),
                i!(0.0),
                i!(1.5),
                i!(4.0),
                i!(1.2, 1.8),
                i!(4.0, 5.0),
            ] {
                test(f, xs, &n(k), Some(s), (vec![], Trv));
            }
            test(f, xs, &TupperIntervalSet::new(), Some(s), (vec![], Trv));
            test(
                f,
                &[&a, &TupperIntervalSet::new()],
                &n(i!(1.0)),
                None,
                (vec![], Trv),
            );
        }

        // Overlapping ranks are not split.
        let (a, b, c) = (set(i!(1.0, 4.0)), set(i!(2.0, 3.0)), set(i!(5.0, 6.0)));
        let xs = &[&a, &b, &c];
        test(
            min,
            xs,
            &n(i!(1.0, 2.0)),
            Some(s),
            (vec![(i!(1.0, 4.0), g0)], Trv),
        );
        test(
            max,
            xs,
            &n(i!(1.0, 2.0)),
            Some(s),
            (vec![(i!(5.0, 6.0), s0), (i!(2.0, 4.0), s1)], Trv),
        );

        // Multiple intervals.
        let x = branch_set(&[(i!(0.0, 1.0), g0, Com), (i!(5.0, 6.0), g0, Com)]);
        let y = set(i!(2.0, 3.0));
        let xs = &[&x, &y];
        let ns = branch_set(&[(i!(1.0), g0, Com), (i!(2.0), g0, Com)]);
        test(
            min,
            xs,
            &n(i!(1.0)),
            None,
            (vec![(i!(0.0, 1.0), g0), (i!(2.0, 3.0), g0)], Dac),
        );
        test(
            max,
            xs,
            &n(i!(1.0)),
            None,
            (vec![(i!(2.0, 3.0), g0), (i!(5.0, 6.0), g0)], Dac),
        );
        test(
            max,
            xs,
            &ns,
            None,
            (
                vec![(i!(0.0, 1.0), g0), (i!(2.0, 3.0), g0), (i!(5.0, 6.0), g0)],
                Dac,
            ),
        );

        // Only intervals with compatible branch maps are combined.
        let t = Site::new(1);
        let t0 = g0.inserted(t, Branch::new(0));
        let t1 = g0.inserted(t, Branch::new(1));
        let x = branch_set(&[(i!(0.0, 1.0), t0, Def), (i!(5.0, 6.0), t1, Def)]);
        let y = branch_set(&[(i!(2.0, 3.0), t1, Com)]);
        let xs = &[&x, &y];
        test(min, xs, &n(i!(1.0)), None, (vec![(i!(2.0, 3.0), t1)], Def));
        test(max, xs, &n(i!(1.0)), None, (vec![(i!(5.0, 6.0), t1)], Def));
        let n_t0 = branch_set(&[(i!(1.0), t0, Com)]);
        test(max, xs, &n_t0, None, (vec![], Trv));
    }

    #[test]
    fn re_sign_nonnegative_bounds() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.re_sign_nonnegative(y, None)
        }

        // The upper bound does not exceed 1.
        test!(
            f,
            i!(0.1),
            i!(-0.1, 0.1),
            (vec![i!(0.7071067811865475, 1.0)], Dac)
        );
        test!(f, i!(1e300), @even i!(0.0, 1e300), (vec![i!(0.7071067811865475, 1.0)], Dac));

        // x^2 + y^2 overflows or underflows.
        let r = (vec![i!(0.7071067811865475, 0.7071067811865477)], Dac);
        test!(f, i!(1e200), @even i!(1e200), r.clone());
        test!(f, i!(1e-200), @even i!(1e-200), r.clone());
        test!(f, i!(3e200), @even i!(4e200), (vec![i!(0.6, 0.6000000000000001)], Dac));
        test!(f, i!(4e-200), @even i!(3e-200), (vec![i!(0.7999999999999999, 0.8)], Dac));
    }

    #[test]
    fn rootn_exact() {
        // m^n < 2^53, so that x = r^n is exact.
        for (n, ms) in [
            (3, [1.0, 3.0, 10.0, 12345.0, 208063.0]),
            (4, [1.0, 3.0, 10.0, 1234.0, 9741.0]),
        ] {
            for m in ms {
                for e in [-80, -1, 0, 1, 80] {
                    let r = m * f64::powi(2.0, e);
                    let x = f64::powi(r, n as i32);
                    assert_eq!(
                        super::rootn(interval!(x, x).unwrap(), n),
                        interval!(r, r).unwrap()
                    );
                    if n == 3 {
                        assert_eq!(
                            super::rootn(interval!(-x, -x).unwrap(), n),
                            interval!(-r, -r).unwrap()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rootn_enclosure() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random_f64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            f64::from_bits(state)
        };
        let mut xs = vec![
            0.0,
            5e-324,
            1e-300,
            1e-270,
            1.0,
            2.0,
            1e270,
            1e300,
            f64::MAX,
        ];
        xs.extend((0..20000).map(|_| random_f64()).filter(|x| x.is_finite()));
        for x in xs {
            for x in [x, -x] {
                for n in [3, 4] {
                    if n == 4 && x < 0.0 {
                        continue;
                    }
                    let y = super::rootn(interval!(x, x).unwrap(), n);
                    let lo = rootn_rd(x, n);
                    let hi = rootn_ru(x, n);
                    assert!(y.inf() <= lo && hi <= y.sup(), "rootn({x:e}, {n}) = {y:?}");
                    let lo_min = (0..3).fold(lo, |x, _| x.next_down());
                    let hi_max = (0..3).fold(hi, |x, _| x.next_up());
                    assert!(
                        lo_min <= y.inf() && y.sup() <= hi_max,
                        "rootn({x:e}, {n}) = {y:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn asin() {
        let f = TupperIntervalSet::asin;
        let pi_2 = Interval::FRAC_PI_2;
        test!(f, @odd i!(0.5, 1.5), (vec![Interval::FRAC_PI_6.convex_hull(pi_2)], Trv));
        test!(f, @odd i!(1.5, 2.0), (vec![], Trv));
        test!(f, Interval::ENTIRE, (vec![(-pi_2).convex_hull(pi_2)], Trv));
    }

    #[test]
    fn acos() {
        let f = TupperIntervalSet::acos;
        test!(
            f,
            i!(0.5, 1.5),
            (vec![I_ZERO.convex_hull(Interval::FRAC_PI_3)], Trv)
        );
        test!(f, i!(1.5, 2.0), (vec![], Trv));
        test!(f, i!(-2.0, -1.5), (vec![], Trv));
        test!(
            f,
            Interval::ENTIRE,
            (vec![I_ZERO.convex_hull(Interval::PI)], Trv)
        );
    }

    #[test]
    fn atan() {
        let f = TupperIntervalSet::atan;
        let pi_2 = Interval::FRAC_PI_2;
        test!(f, @odd i!(1.0, f64::INFINITY), (vec![Interval::FRAC_PI_4.convex_hull(pi_2)], Dac));
        test!(f, Interval::ENTIRE, (vec![(-pi_2).convex_hull(pi_2)], Dac));
    }

    #[test]
    fn pow_negative_base_noninteger_exponent() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.pow(y, None)
        }

        let x = i!(-2.0, -1.0);
        test!(f, x, i!(0.25, 0.75), (vec![], Trv));
        test!(f, x, i!(1.5, 2.5), (vec![i!(1.0, 4.0)], Trv));
        test!(
            f,
            x,
            i!(0.5, 2.5),
            (vec![i!(-2.0, -1.0), i!(1.0, 4.0)], Trv)
        );
        test!(
            f,
            x,
            i!(-2.5, -0.5),
            (vec![i!(-1.0, -0.5), i!(0.25, 1.0)], Trv)
        );
        test!(f, x, i!(f64::NEG_INFINITY, 0.5), (vec![i!(-1.0, 1.0)], Trv));

        // n ∈ {0, 2, 4} and n ∈ {1, 3, 5}.
        test!(
            f,
            i!(-3.0, -2.0),
            i!(0.0, 5.0),
            (vec![i!(-243.0, -2.0), i!(1.0, 81.0)], Trv)
        );

        test!(
            f,
            i!(-1.0, 0.0),
            i!(-1.5, -0.5),
            (vec![i!(f64::NEG_INFINITY, -1.0)], Trv)
        );
        test!(
            f,
            i!(-1.0, 1.0),
            i!(-1.5, -0.5),
            (
                vec![i!(f64::NEG_INFINITY, -1.0), i!(1.0, f64::INFINITY)],
                Trv
            )
        );
        test!(f, i!(-1.0, 1.0), i!(0.5, 1.5), (vec![i!(-1.0, 1.0)], Trv));

        // [2^60, 2^60 + 256] contains odd integers, although no f64 number in it is odd.
        test!(
            f,
            i!(-1.0),
            i!(1152921504606846976.0, 1152921504606847232.0),
            (vec![i!(-1.0), i!(1.0)], Trv)
        );
    }

    #[test]
    fn pow_odd_negative_exponent_branches() {
        let site = Some(Site::new(0));
        let y = TupperIntervalSet::from(const_dec_interval!(-1.0, -1.0));

        let x = TupperIntervalSet::from(const_dec_interval!(0.0, 1.0));
        let z = x.pow(&y, site);
        assert!(z.iter().all(|z| z.g == BranchMap::new()));

        let x = TupperIntervalSet::from(const_dec_interval!(-1.0, 1.0));
        let z = x.pow(&y, site);
        assert_eq!(z.len(), 2);
        assert!(z.iter().all(|z| z.g != BranchMap::new()));
    }

    #[test]
    fn undefined_for_below_0() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.undefined_for(UndefinedDomain::BELOW_0)
        }

        test!(f, i!(-2.0, -1.0), (vec![], Trv));
        test!(f, i!(-1.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(0.0), (vec![i!(0.0)], Com));
        test!(f, i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Com));
    }

    #[test]
    fn undefined_for_at_or_below_0() {
        fn f(x: &TupperIntervalSet) -> TupperIntervalSet {
            x.undefined_for(UndefinedDomain::AT_0 | UndefinedDomain::BELOW_0)
        }

        test!(f, i!(-2.0, -1.0), (vec![], Trv));
        test!(f, i!(-1.0, 0.0), (vec![], Trv));
        test!(f, i!(-1.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(1.0), (vec![i!(1.0)], Com));
    }
}
