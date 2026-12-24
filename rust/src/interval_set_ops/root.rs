use super::{insert_intervals, ranks, I_ONE, I_ZERO};
use crate::interval_set::{BranchMap, Site, TupperInterval, TupperIntervalSet};
use inari::{const_interval, interval, DecInterval, Decoration, Interval};
use itertools::Itertools;
use smallvec::{smallvec, SmallVec};

impl TupperIntervalSet {
    /// Returns the `k`-th smallest real root, counted with multiplicity, of the polynomial
    /// a₀ + a₁ y + ⋯ + aₙ yⁿ, where `cs` = [a₀, …, aₙ].
    pub fn root(cs: &[&Self], k: &Self, site: Option<Site>) -> Self {
        assert!(!cs.is_empty());
        let mut rs = Self::new();
        // A polynomial of degree at most n has at most n roots.
        let max_count = cs.len() - 1;
        let (ks, undefined) = if max_count == 0 {
            (smallvec![], true)
        } else {
            ranks(k, max_count)
        };
        if undefined {
            // Lowers the decoration to Trv, since the function is undefined for some `k`.
            rs.insert(TupperInterval::new(DecInterval::EMPTY, BranchMap::new()));
        }
        if ks.is_empty() {
            return rs;
        }

        for xs in cs.iter().copied().multi_cartesian_product() {
            let Some(g) = xs.iter().try_fold(BranchMap::new(), |g, x| g.union(x.g)) else {
                continue;
            };
            let dec = xs.iter().fold(Decoration::Dac, |d, x| d.min(x.d));
            let mut a = xs.iter().map(|x| x.x).collect::<Poly>();
            if !a.iter().all(|a| a.is_common_interval()) {
                if let Some(b) = divide_by_unbounded(&a) {
                    a = b;
                } else {
                    for &(k_g, _, _, _) in &ks {
                        if let Some(g) = g.union(k_g) {
                            let y = DecInterval::set_dec(Interval::ENTIRE, Decoration::Trv);
                            rs.insert(TupperInterval::new(y, g));
                        }
                    }
                    continue;
                }
            }
            while a.last() == Some(&I_ZERO) {
                a.pop();
            }
            if a.len() < 2 {
                // The polynomial is either zero or a nonzero constant.
                rs.insert(TupperInterval::new(DecInterval::EMPTY, BranchMap::new()));
                continue;
            }

            let cs = components(&a);
            for &(k_g, ka, kb, k_dec) in &ks {
                let Some(g) = g.union(k_g) else {
                    continue;
                };
                let mut dec = dec.min(k_dec);
                let mut ys = SmallVec::<[Interval; 4]>::new();
                for k in ka..=kb {
                    let (js, k_dec) = locate(&cs, k);
                    if k_dec == Decoration::Trv {
                        // The k-th root may not exist.
                        rs.insert(TupperInterval::new(DecInterval::EMPTY, BranchMap::new()));
                    }
                    dec = dec.min(k_dec);
                    for j in js {
                        if !ys.contains(&cs[j].y) {
                            ys.push(cs[j].y);
                        }
                    }
                }
                let mut ys = ys.into_iter().map(|y| DecInterval::set_dec(y, dec));
                match (ys.next(), ys.next(), ys.next()) {
                    (Some(y0), y1, None) => insert_intervals(&mut rs, (y0, y1), g, site),
                    (Some(y0), Some(y1), Some(y2)) => {
                        for y in [y0, y1, y2].into_iter().chain(ys) {
                            rs.insert(TupperInterval::new(y, g));
                        }
                    }
                    _ => (),
                }
            }
        }
        rs.normalize(false);
        rs
    }
}

/// A maximal interval in which the polynomials in the family may have roots, together with
/// bounds on the number of the roots of each polynomial in it, counted with multiplicity.
/// If `parity_known` is `true`, the numbers are `min_count`, `min_count + 2`, …, `max_count`.
#[derive(Clone, Debug)]
struct Component {
    y: Interval,
    min_count: usize,
    max_count: usize,
    parity_known: bool,
}

/// Whether every polynomial in the family is positive or negative on an interval, or
/// some may vanish on it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Label {
    Neg,
    Pos,
    Zero,
}

type Poly = SmallVec<[Interval; 12]>;
type Segments = SmallVec<[(Interval, Label); 16]>;

/// The maximum number of bisections performed by [`label_unit_interval`].
const MAX_BISECTIONS: usize = 1024;

/// Returns the coefficients of p in the Bernstein basis of degree n on [0, 1],
/// where n = `p`.len() - 1.
fn bernstein(p: &[Interval]) -> Poly {
    let n = p.len() - 1;
    // bᵢ = ∑_{j=0}^i C(i, j) cⱼ, where cⱼ = pⱼ / C(n, j).
    let mut b = p
        .iter()
        .enumerate()
        .map(|(j, &p)| p / binomial(n, j))
        .collect::<Poly>();
    for r in 1..=n {
        for i in (r..=n).rev() {
            b[i] = b[i] + b[i - 1];
        }
    }
    b
}

/// Returns an enclosure of C(n, k).
fn binomial(n: usize, k: usize) -> Interval {
    let k = k.min(n - k);
    let c = (1..=k).try_fold(1u64, |c, j| {
        Some(c.checked_mul((n - k + j) as u64)? / j as u64)
    });
    match c {
        Some(c) if c <= 1 << 53 => point(c as f64),
        _ => (1..=k).fold(I_ONE, |c, j| {
            c * point((n - k + j) as f64) / point(j as f64)
        }),
    }
}

/// Returns a number s between `a` and `b` such that p(t) is positive (if `positive`) or
/// negative (otherwise) for every t between s and `b` except `b`.
///
/// Precondition: p changes sign at most once between `a` and `b`, and p(t) has the sign for
/// t close to `b`.
fn boundary(p: &[Interval], a: f64, b: f64, positive: bool) -> f64 {
    let eval = |x: f64| {
        p.iter()
            .rev()
            .fold((0.0, 0.0), |(y, dy), c| (y * x + c.inf(), dy * x + y))
    };
    let has_sign = |x: f64| {
        let y = horner(p, point(x));
        if positive {
            y.inf() > 0.0
        } else {
            y.sup() < 0.0
        }
    };

    // Approximates the root of p by Newton's method safeguarded by bisection.
    let (mut lo, mut hi) = (a, b);
    let mut x = 0.5 * (a + b);
    let mut dx_prev = f64::INFINITY;
    for _ in 0..200 {
        let (y, dy) = eval(x);
        if y == 0.0 {
            break;
        }
        if (y > 0.0) == positive {
            hi = x;
        } else {
            lo = x;
        }
        let dx = y / dy;
        let x_newton = x - dx;
        // Bisects instead if the Newton step leaves the bracket or is not at most half
        // the previous step.
        let next = if ((lo < x_newton && x_newton < hi) || (hi < x_newton && x_newton < lo))
            && 2.0 * dx.abs() <= dx_prev
        {
            dx_prev = dx.abs();
            Some(x_newton)
        } else {
            let m = midpoint(lo, hi);
            dx_prev = m.map_or(0.0, |m| (m - x).abs());
            m
        };
        match next {
            Some(next) if key(next).abs_diff(key(x)) > 2 => x = next,
            _ => break,
        }
    }

    // Moves `x` towards `b` until p(x) has the sign.
    let mut step = 1;
    while x != b && !has_sign(x) {
        x = step_towards(x, b, step);
        step *= 2;
    }
    x
}

/// Returns the components of the set of the real roots of the polynomials
/// a₀ + a₁ y + ⋯ + aₙ yⁿ with aᵢ ∈ `a`\[i\] in ascending order.
///
/// Precondition: n ≥ 1, `a`\[n\] ≠ {0}, and every `a`\[i\] is bounded.
fn components(a: &[Interval]) -> SmallVec<[Component; 4]> {
    let n = a.len() - 1;
    let neg_if_odd = |i: usize| if i % 2 == 1 { -a[i] } else { a[i] };
    // The intervals [-∞, -1], [-1, 0], [0, 1] and [1, +∞] of y are mapped to [0, 1] of t
    // by y = -1/t, -t, t and 1/t, respectively. The polynomials tⁿ p(-1/t), p(-t), p(t) and
    // tⁿ p(1/t) have the same sign as p(y) for t > 0, and the same roots with the same
    // multiplicities except at t = 0.
    let f_neg_inv = (0..=n).map(|j| neg_if_odd(n - j)).collect::<Poly>();
    let f_neg = (0..=n).map(neg_if_odd).collect::<Poly>();
    let f_inv = (0..=n).map(|j| a[n - j]).collect::<Poly>();

    let mut segs = Segments::new();
    let mut ts = Segments::new();
    label_unit_interval(&f_neg_inv, false, &mut ts);
    segs.extend(ts.drain(..).map(|(t, l)| (-(I_ONE / t), l)));
    label_unit_interval(&f_neg, true, &mut ts);
    segs.extend(ts.drain(..).rev().map(|(t, l)| (-t, l)));
    label_unit_interval(a, true, &mut ts);
    segs.append(&mut ts);
    label_unit_interval(&f_inv, false, &mut ts);
    segs.extend(ts.drain(..).rev().map(|(t, l)| (I_ONE / t, l)));

    let segs = segs.into_iter().coalesce(|(x, l), (y, m)| {
        if l == m {
            Ok((x.convex_hull(y), l))
        } else {
            Err(((x, l), (y, m)))
        }
    });
    let segs = segs.collect::<SmallVec<[_; 16]>>();

    let mut cs = SmallVec::new();
    for (i, &(y, l)) in segs.iter().enumerate() {
        if l != Label::Zero {
            continue;
        }
        if !y.is_common_interval() {
            cs.push(Component {
                y,
                min_count: 0,
                max_count: n,
                parity_known: false,
            });
            continue;
        }
        // A bounded component has neighbors on both sides, since the first and the last
        // segments are unbounded.
        let sign_changes = segs[i - 1].1 != segs[i + 1].1;
        let min_count = sign_changes as usize;
        // By Rolle's theorem, p has at most k roots in y if p⁽ᵏ⁾ has none.
        let k = if !horner_derivative(a, y).contains(0.0) {
            1
        } else {
            let c = taylor_shift(a, y.mid());
            (1..=n)
                .find(|&k| !derivative_range(&c, k, y.rad()).contains(0.0))
                .unwrap_or(n)
        };
        // The number of roots is odd iff p changes sign.
        let max_count = k - (k - min_count) % 2;
        if k >= 2 && a.iter().all(|a| a.is_singleton()) {
            if let Some(x) = exact_multiple_root(a, y, k) {
                cs.push(Component {
                    y: interval!(x, x).unwrap(),
                    min_count: k,
                    max_count: k,
                    parity_known: true,
                });
                continue;
            }
        }
        cs.push(Component {
            y,
            min_count,
            max_count,
            parity_known: true,
        });
    }
    cs
}

/// Returns the Bernstein coefficients of a polynomial on the left and the right halves
/// of an interval, given the ones on the interval.
fn de_casteljau(b: &[Interval]) -> (Poly, Poly) {
    let n = b.len() - 1;
    let mut w = Poly::from_slice(b);
    let mut left = w.clone();
    let mut right = w.clone();
    for r in 1..=n {
        for i in 0..=n - r {
            w[i] = half(w[i] + w[i + 1]);
        }
        left[r] = w[0];
        right[n - r] = w[n - r];
    }
    (left, right)
}

/// Returns an enclosure of p⁽ᵏ⁾(m + h) / k! over h ∈ [-r, r], where `c` are
/// the coefficients of p(m + h) as a polynomial in h.
fn derivative_range(c: &[Interval], k: usize, r: f64) -> Interval {
    let r = point(r);
    let mut y = c[k];
    // r^(j - k).
    let mut r_pow = I_ONE;
    for (j, &c) in c.iter().enumerate().skip(k + 1) {
        r_pow *= r;
        let s = r_pow.sup();
        let h_pow = if (j - k) % 2 == 0 {
            interval!(0.0, s).unwrap()
        } else {
            interval!(-s, s).unwrap()
        };
        y += binomial(j, k) * c * h_pow;
    }
    y
}

/// Returns enclosures of the coefficients of p/aₘ, which has the same roots as p, if they are
/// bounded, where aₘ is an unbounded coefficient of p that does not contain zero.
fn divide_by_unbounded(a: &[Interval]) -> Option<Poly> {
    let m = a
        .iter()
        .position(|c| !c.is_common_interval() && !c.contains(0.0))?;
    let b = a
        .iter()
        .enumerate()
        .map(|(i, &c)| if i == m { I_ONE } else { c / a[m] })
        .collect::<Poly>();
    b.iter().all(|c| c.is_common_interval()).then_some(b)
}

/// Returns a number x ∈ `y` such that p(x) = p'(x) = ⋯ = p⁽ᵏ⁻¹⁾(x) = 0, if found.
///
/// Precondition: p⁽ᵏ⁾ has no root in `y`.
fn exact_multiple_root(p: &[Interval], y: Interval, k: usize) -> Option<f64> {
    /// The maximum number of candidates to test.
    const MAX_TESTS: u64 = 1024;
    // p⁽ᵏ⁻¹⁾ is strictly monotone in `y`.
    let increasing = derivative_range(&taylor_shift(p, y.mid()), k, y.rad()).inf() > 0.0;
    // The coefficients of p⁽ᵏ⁻¹⁾ / (k - 1)!.
    let q = (k - 1..p.len())
        .map(|j| binomial(j, k - 1) * p[j])
        .collect::<Poly>();
    let has_sign = |x: f64, positive: bool| {
        let y = horner(&q, point(x));
        if positive {
            y.inf() > 0.0
        } else {
            y.sup() < 0.0
        }
    };
    // Narrows `y` to [a, b] so that the root of p⁽ᵏ⁻¹⁾ lies between the points where
    // the sign of p⁽ᵏ⁻¹⁾ is verified.
    let narrow = |mut a: f64, mut b: f64, positive: bool| {
        while let Some(x) = midpoint(a, b) {
            if has_sign(x, positive) {
                a = x;
            } else {
                b = x;
            }
        }
        a
    };
    let a = narrow(y.inf(), y.sup(), !increasing);
    let b = narrow(y.sup(), y.inf(), increasing);

    // Tests the numbers in [a, b] with fewer significant bits first, since p(x), p'(x), …,
    // p⁽ᵏ⁻¹⁾(x) can be computed exactly only if x has few of them: zero, and then the odd
    // multiples of g, where g is a power of two that is halved at each step.
    let is_root = |x: f64| {
        horner(p, point(x)) == I_ZERO && taylor_shift(p, x)[..k].iter().all(|&c| c == I_ZERO)
    };
    if a <= 0.0 && 0.0 <= b && is_root(0.0) {
        return Some(0.0);
    }
    let mut n_tests = 0;
    let mut g = 2.0_f64.powi(a.abs().max(b.abs()).log2().ceil() as i32);
    let min_g = (f64::EPSILON * g).max(f64::from_bits(1));
    while g >= min_g {
        let i0 = (a / g).ceil();
        let i1 = (b / g).floor();
        n_tests += ((i1 - i0) / 2.0 + 1.0).max(0.0) as u64;
        if n_tests > MAX_TESTS {
            return None;
        }
        let mut i = if i0 % 2.0 == 0.0 { i0 + 1.0 } else { i0 };
        while i <= i1 {
            if is_root(i * g) {
                return Some(i * g);
            }
            i += 2.0;
        }
        g *= 0.5;
    }
    None
}

/// The inverse of [`key`].
fn from_key(i: i64) -> f64 {
    f64::from_bits((i ^ ((i >> 63) & i64::MAX)) as u64)
}

fn half(x: Interval) -> Interval {
    const HALF: Interval = const_interval!(0.5, 0.5);
    let (a, b) = (0.5 * x.inf(), 0.5 * x.sup());
    // The products are exact unless they are subnormal.
    if 2.0 * a == x.inf() && 2.0 * b == x.sup() {
        interval!(a, b).unwrap()
    } else {
        x * HALF
    }
}

fn horner(p: &[Interval], x: Interval) -> Interval {
    p.iter().rev().fold(I_ZERO, |y, &c| y * x + c)
}

/// Evaluates p' at x by Horner's method.
fn horner_derivative(p: &[Interval], x: Interval) -> Interval {
    p.iter()
        .rev()
        .fold((I_ZERO, I_ZERO), |(y, dy), &c| (y * x + c, dy * x + y))
        .1
}

fn hull(xs: &[Interval]) -> Interval {
    xs.iter().fold(Interval::EMPTY, |h, &x| h.convex_hull(x))
}

/// Maps the finite `f64` numbers to `i64` preserving the order.
fn key(x: f64) -> i64 {
    let i = x.to_bits() as i64;
    i ^ ((i >> 63) & i64::MAX)
}

/// Labels [t0, t1] and returns `true`, or returns `false` if it needs to be bisected,
/// where `b_lo` and `b_hi` are the Bernstein coefficients of `lo` and `hi` on [t0, t1].
fn label_subinterval(
    lo: &[Interval],
    hi: &[Interval],
    b_lo: &[Interval],
    b_hi: &[Interval],
    t0: f64,
    t1: f64,
    out: &mut Segments,
) -> bool {
    let t = interval!(t0, t1).unwrap();
    // The range of a polynomial is contained in the convex hull of its Bernstein coefficients.
    let lo_t = hull(b_lo);
    let hi_t = hull(b_hi);
    if lo_t.inf() > 0.0 {
        out.push((t, Label::Pos));
        return true;
    }
    if hi_t.sup() < 0.0 {
        out.push((t, Label::Neg));
        return true;
    }
    if lo_t.sup() <= 0.0 && hi_t.inf() >= 0.0 {
        out.push((t, Label::Zero));
        return true;
    }

    // By Descartes' rule of signs, a polynomial has at most one root in (t0, t1) if its
    // Bernstein coefficients change sign at most once, ignoring zeros. Then, {t | lo(t) > 0} and
    // {t | hi(t) < 0} adjoin t0 or t1 if they are nonempty.
    let at_most_one_root = |b: &[Interval]| sign_changes(b).is_some_and(|n| n <= 1);
    if (lo_t.sup() <= 0.0 || at_most_one_root(b_lo))
        && (hi_t.inf() >= 0.0 || at_most_one_root(b_hi))
    {
        // The subinterval on which p(t) is positive (if `positive`) or negative (otherwise)
        // except at t0 and t1, which is [s, t1] if the flag is `true`, or [t0, s] otherwise.
        let part = |p: &[Interval], b: &[Interval], positive: bool| {
            // The signs of p(t) for t close to t0 and t1 are those of the first and the last
            // nonzero Bernstein coefficients, respectively.
            let has_sign = |c: &&Interval| {
                if positive {
                    c.inf() > 0.0
                } else {
                    c.sup() < 0.0
                }
            };
            let first = b.iter().find(|&&c| c != I_ZERO).filter(has_sign).is_some();
            let last = b
                .iter()
                .rev()
                .find(|&&c| c != I_ZERO)
                .filter(has_sign)
                .is_some();
            match (first, last) {
                // Then, all Bernstein coefficients have the sign or are zero.
                (true, true) => Some((t0, true)),
                (false, true) => Some((boundary(p, t0, t1, positive), true)),
                (true, false) => Some((boundary(p, t1, t0, positive), false)),
                (false, false) => None,
            }
        };
        let pos = if lo_t.sup() <= 0.0 {
            None
        } else {
            part(lo, b_lo, true)
        };
        let neg = if hi_t.inf() >= 0.0 {
            None
        } else {
            part(hi, b_hi, false)
        };
        let mut prefix = None;
        let mut suffix = None;
        for (part, label) in [(pos, Label::Pos), (neg, Label::Neg)] {
            match part {
                Some((s, false)) => prefix = Some((s, label)),
                Some((s, true)) => suffix = Some((s, label)),
                None => (),
            }
        }
        let z0 = prefix.map_or(t0, |(s, _)| s);
        let z1 = suffix.map_or(t1, |(s, _)| s);
        // The first and the last Bernstein coefficients are the values at t0 and t1.
        if b_lo[0] == I_ZERO || b_hi[0] == I_ZERO {
            out.push((point(t0), Label::Zero));
        }
        if let Some((s, label)) = prefix {
            out.push((interval!(t0, s).unwrap(), label));
        }
        if z0 < z1 {
            out.push((interval!(z0, z1).unwrap(), Label::Zero));
        }
        if let Some((s, label)) = suffix {
            out.push((interval!(s, t1).unwrap(), label));
        }
        if b_lo[b_lo.len() - 1] == I_ZERO || b_hi[b_hi.len() - 1] == I_ZERO {
            out.push((point(t1), Label::Zero));
        }
        return true;
    }

    false
}

/// Appends to `out` intervals that cover [0, 1] in ascending order, each with a label
/// that tells the signs of the polynomials f₀ + f₁ t + ⋯ + fₙ tⁿ with fᵢ ∈ `f`\[i\] on it.
///
/// If `at_zero` is `false`, the roots at t = 0 are ignored.
fn label_unit_interval(f: &[Interval], at_zero: bool, out: &mut Segments) {
    // For t ≥ 0, the values of the polynomials at t form the interval [lo(t), hi(t)].
    let lo = f.iter().map(|f| point(f.inf())).collect::<Poly>();
    let hi = f.iter().map(|f| point(f.sup())).collect::<Poly>();
    // Removes the factor tⁱ, which does not change the sign for t > 0, so that a multiple root
    // at t = 0 is not approached by bisection.
    let strip = |p: &[Interval]| {
        let i = p.iter().position(|&c| c != I_ZERO).unwrap_or(p.len() - 1);
        Poly::from_slice(&p[i..])
    };
    let lo = strip(&lo);
    let hi = strip(&hi);
    if at_zero && f[0].contains(0.0) {
        out.push((I_ZERO, Label::Zero));
    }
    // The subintervals to be labeled, the leftmost one last.
    let mut boxes = vec![(0.0, 1.0, bernstein(&lo), bernstein(&hi))];
    let mut n_bisections = 0;
    while let Some((t0, t1, b_lo, b_hi)) = boxes.pop() {
        if label_subinterval(&lo, &hi, &b_lo, &b_hi, t0, t1, out) {
            continue;
        }
        // Since t0 and t1 are dyadic numbers obtained by bisecting [0, 1], the midpoint is exact
        // unless it equals t0 or t1.
        let m = 0.5 * (t0 + t1);
        // Bisection does not help if the values are indistinguishable from zero or overflow.
        let hopeless = |b: &[Interval]| {
            b.iter().all(|c| c.contains(0.0)) || b.iter().any(|c| !c.is_common_interval())
        };
        if n_bisections == MAX_BISECTIONS
            || m <= t0
            || m >= t1
            || hopeless(&b_lo)
            || hopeless(&b_hi)
        {
            out.push((interval!(t0, t1).unwrap(), Label::Zero));
            continue;
        }
        n_bisections += 1;
        let (b_lo0, b_lo1) = de_casteljau(&b_lo);
        let (b_hi0, b_hi1) = de_casteljau(&b_hi);
        boxes.push((m, t1, b_lo1, b_hi1));
        boxes.push((t0, m, b_lo0, b_hi0));
    }
}

/// Returns the indices of the components that can contain the `k`-th smallest root (0-based),
/// and the decoration of the root as a function of the coefficients.
fn locate(cs: &[Component], k: usize) -> (SmallVec<[usize; 4]>, Decoration) {
    let mut js = SmallVec::new();
    // The number of roots in the components preceding the current one is one of
    // `sum_min`, `sum_min + step`, …, `sum_max`.
    let mut sum_min = 0;
    let mut sum_max = 0;
    let mut step = 2;
    let mut exact = true;
    for (j, c) in cs.iter().enumerate() {
        // The k-th root lies in the component iff s ≤ k < s + c, where s and c are the numbers
        // of roots in the preceding components and in the component, respectively.
        if (sum_min..=sum_max)
            .step_by(step)
            .any(|s| s <= k && k < s + c.max_count)
        {
            js.push(j);
        }
        if js.iter().all(|&i| i == j) {
            exact = exact && c.min_count == c.max_count;
        }
        sum_min += c.min_count;
        sum_max += c.max_count;
        if !c.parity_known {
            step = 1;
        }
    }
    let dec = if sum_min <= k {
        Decoration::Trv
    } else if js.len() == 1 && exact {
        // The number of roots in each component up to the one that contains the k-th root
        // is constant, thus the k-th root is continuous.
        Decoration::Dac
    } else {
        Decoration::Def
    };
    (js, dec)
}

/// Returns the number halfway between `a` and `b` in the ordering of the finite `f64` numbers,
/// or `None` if there is no number strictly between them.
fn midpoint(a: f64, b: f64) -> Option<f64> {
    let (i, j) = (key(a), key(b));
    if i.abs_diff(j) <= 1 {
        return None;
    }
    Some(from_key((i >> 1) + (j >> 1) + (i & j & 1)))
}

fn point(x: f64) -> Interval {
    interval!(x, x).unwrap()
}

/// Returns the number of sign changes in `b` ignoring zeros, or `None` if the sign of
/// some element is unknown.
fn sign_changes(b: &[Interval]) -> Option<usize> {
    let mut n = 0;
    let mut prev = 0;
    for &c in b {
        let s = if c.inf() > 0.0 {
            1
        } else if c.sup() < 0.0 {
            -1
        } else if c == I_ZERO {
            continue;
        } else {
            return None;
        };
        if prev != 0 && s != prev {
            n += 1;
        }
        prev = s;
    }
    Some(n)
}

/// Returns the number `n` steps away from `a` towards `b` in the ordering of
/// the finite `f64` numbers, or `b` if it is closer.
fn step_towards(a: f64, b: f64, n: u64) -> f64 {
    let (i, j) = (key(a), key(b));
    if i.abs_diff(j) <= n {
        b
    } else if i < j {
        from_key(i + n as i64)
    } else {
        from_key(i - n as i64)
    }
}

/// Returns the coefficients of p(m + h) as a polynomial in h.
fn taylor_shift(p: &[Interval], m: f64) -> Poly {
    let m = point(m);
    let mut c = Poly::from_slice(p);
    let n = c.len() - 1;
    for i in 0..n {
        for j in (i..n).rev() {
            c[j] = c[j] + m * c[j + 1];
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set::Branch;
    use inari::{const_interval, Decoration::*};

    fn eval(a: &[Interval], k: Interval, site: Option<Site>) -> TupperIntervalSet {
        let a = a
            .iter()
            .map(|&a| TupperIntervalSet::from(DecInterval::new(a)))
            .collect::<Vec<_>>();
        let a = a.iter().collect::<Vec<_>>();
        let k = TupperIntervalSet::from(DecInterval::new(k));
        let mut y = TupperIntervalSet::root(&a, &k, site);
        y.normalize(true);
        y
    }

    // Checks that the result is a single interval with decoration `d` that contains `y`
    // and exceeds it by at most `ulps` ulps at each endpoint.
    fn check(a: &[Interval], k: f64, y: Interval, d: Decoration, ulps: u64) {
        let r = eval(a, point(k), None);
        let r = r.iter().exactly_one().unwrap();
        assert!(y.subset(r.x), "{:?} ⊄ {:?}", y, r.x);
        assert!(
            key(y.inf()).abs_diff(key(r.x.inf())) <= ulps,
            "{:?} vs {:?}",
            y,
            r.x
        );
        assert!(
            key(y.sup()).abs_diff(key(r.x.sup())) <= ulps,
            "{:?} vs {:?}",
            y,
            r.x
        );
        assert_eq!(r.d, d);
    }

    fn check_undefined(a: &[Interval], k: f64) {
        let r = eval(a, point(k), None);
        assert!(r.is_empty());
    }

    #[test]
    fn root() {
        let p = point;
        let i = |a: f64, b: f64| interval!(a, b).unwrap();

        // Simple roots.
        let a = [p(-6.0), p(11.0), p(-6.0), p(1.0)];
        check(&a, 1.0, p(1.0), Dac, 4);
        check(&a, 2.0, p(2.0), Dac, 32);
        check(&a, 3.0, p(3.0), Dac, 32);
        check_undefined(&a, 4.0);
        let a = [p(-2.0), p(0.0), p(1.0)];
        let sqrt2 = const_interval!(1.414213562373095, 1.4142135623730951);
        check(&a, 1.0, -sqrt2, Dac, 4);
        check(&a, 2.0, sqrt2, Dac, 4);
        let a = [p(-1e20), p(0.0), p(1.0)];
        check(&a, 1.0, p(-1e10), Dac, 4);
        check(&a, 2.0, p(1e10), Dac, 4);
        let a = [p(1.0), p(0.0), p(1.0)];
        check_undefined(&a, 1.0);

        // Multiple roots are counted with multiplicity.
        let a = [p(0.0), p(0.0), p(0.0), p(1.0)];
        for k in 1..=3 {
            check(&a, k as f64, p(0.0), Dac, 0);
        }
        check_undefined(&a, 4.0);
        // (y - 1)² (y - 2)².
        let a = [p(4.0), p(-12.0), p(13.0), p(-6.0), p(1.0)];
        check(&a, 1.0, p(1.0), Dac, 0);
        check(&a, 2.0, p(1.0), Dac, 0);
        check(&a, 3.0, p(2.0), Dac, 0);
        check(&a, 4.0, p(2.0), Dac, 0);
        // (y + 1/2)³ (y - 3).
        let a = [p(-0.375), p(-2.125), p(-3.75), p(-1.5), p(1.0)];
        check(&a, 3.0, p(-0.5), Dac, 0);
        check(&a, 4.0, p(3.0), Dac, 8);

        // 3 (y + 11/4)² (y² + y + 9/8).
        let a = [
            p(3267.0 / 128.0),
            p(165.0 / 4.0),
            p(681.0 / 16.0),
            p(19.5),
            p(3.0),
        ];
        check(&a, 1.0, p(-2.75), Dac, 0);
        check(&a, 2.0, p(-2.75), Dac, 0);
        check_undefined(&a, 3.0);

        // Large roots of a polynomial of a high degree.
        let mut a = vec![p(0.0); 11];
        a[0] = p(-(2.0_f64.powi(200)));
        a[10] = p(1.0);
        check(&a, 1.0, p(-(2.0_f64.powi(20))), Dac, 4);
        check(&a, 2.0, p(2.0_f64.powi(20)), Dac, 4);
        let mut a = vec![p(0.0); 172];
        a[0] = p(-1.0);
        a[171] = p(1.0);
        check(&a, 1.0, p(1.0), Dac, 0);

        // Coefficients close to the overflow threshold, which used to exhaust the stack.
        let a = [
            i(1e-300, 7.0),
            i(0.24, 1.0),
            i(-6.72, 1.0),
            i(-1.7e308, -0.1),
            i(-2.37, 5e-324),
            p(1.7e308),
        ];
        eval(&a, p(5.0), None);

        // The real root of y⁵ + y - x for x ∈ [1, 1.01].
        let a = [i(-1.01, -1.0), p(1.0), p(0.0), p(0.0), p(0.0), p(1.0)];
        let y = const_interval!(0.7548776662466927, 0.7586655939714523);
        check(&a, 1.0, y, Dac, 4);

        // The roots of y² - 3y + x merge and disappear at x = 9/4.
        let a = [i(2.0, 2.5), p(-3.0), p(1.0)];
        check(&a, 1.0, i(1.0, 2.0), Trv, 4);
        check(&a, 2.0, i(1.0, 2.0), Trv, 4);
        let r = eval(&a, p(3.0), None);
        assert!(r.is_empty() && r.decoration() == Trv);

        // The smallest root of y³ - 3y + x jumps at x = -2, where the smaller two of the roots
        // merge and disappear.
        let a = [i(-2.001, -1.999), p(-3.0), p(0.0), p(1.0)];
        let r = eval(&a, p(1.0), Some(Site::new(0)));
        assert_eq!(r.len(), 2);
        assert_eq!(r.decoration(), Def);
        let ys = r.iter().map(|y| (y.x, y.g)).collect::<Vec<_>>();
        let g0 = BranchMap::new().inserted(Site::new(0), Branch::new(0));
        let g1 = BranchMap::new().inserted(Site::new(0), Branch::new(1));
        assert!(ys[0].0.subset(i(-1.1, -0.9)) && ys[0].1 == g0);
        assert!(ys[1].0.subset(i(1.9, 2.1)) && ys[1].1 == g1);

        // 1 + a y for a ∈ [-1/1000, 1/1000], whose root goes to infinity as a → 0.
        let a = [p(1.0), i(-1e-3, 1e-3)];
        let r = eval(&a, p(1.0), None);
        let ys = r.iter().map(|y| y.x).collect::<Vec<_>>();
        assert_eq!(r.decoration(), Trv);
        assert_eq!(ys.len(), 2);
        assert!(ys[0].inf() == f64::NEG_INFINITY && ys[0].sup() >= -1e3 && ys[0].sup() < -999.0);
        assert!(ys[1].sup() == f64::INFINITY && ys[1].inf() <= 1e3 && ys[1].inf() > 999.0);

        // 1 + a y + y² for a ∈ [3, +∞], whose larger root lies in [(-3 + √5)/2, 0).
        let a = [p(1.0), i(3.0, f64::INFINITY), p(1.0)];
        let r = eval(&a, p(2.0), None);
        assert!(r.iter().any(|y| y.x.subset(i(-0.4, 0.0))));

        // Undefined cases.
        check_undefined(&[p(1.0)], 1.0);
        check_undefined(&[p(0.0), p(0.0)], 1.0);
        check_undefined(&[p(1.0), p(1.0)], 0.0);
        check_undefined(&[p(1.0), p(1.0)], 1.5);
        check_undefined(&[p(1.0), p(1.0)], 2.0);
    }
}
