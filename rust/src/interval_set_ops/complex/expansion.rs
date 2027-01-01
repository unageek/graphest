//! Expansions of the Bessel functions and Eₙ(z) in the order and the argument.
//!
//! A cell is the region where |n - n₀| ≤ ρ and |z - z₀| ≤ h. For n = n₀ + ρ s and z = z₀ + h t,
//! fₙ(z) is expanded over the cell as ∑ₖ bₖ(s) tᵏ = ∑ⱼₖ cⱼₖ sʲ tᵏ. bₖ(s) is obtained
//! by a recurrence relation from fₙ(z₀) and fₙ₊₁(z₀) for the Bessel functions, and from Eₙ(z₀)
//! and exp(-z₀) for Eₙ(z). By the trapezoidal rule for Cauchy's integral,
//! cⱼₖ ≈ (1/N) ∑ₛ bₖ(s) s⁻ʲ, where s runs over N equally spaced points on the unit circle.
//! It converges rapidly as N → ∞ since fₙ(z) is an entire function of n.
//!
//! The expansions are cached and shared by the boxes in the same cell.

use crate::{
    arb::Acb,
    arb_interval_set_ops::{exp, ln, roots_of_unity},
    ast::QuaternaryComplexOp,
    interval_set_ops::{
        complex::{
            arithmetic::Complex,
            bessel::{bounds, recurrence},
            disk::Disk,
            exp_integral,
            scaled::Scaled,
            taylor_model::{target_error, TaylorModel},
        },
        i, I_ONE, I_ZERO,
    },
};
use inari::{const_interval, interval, Interval};
use kevy_hash::FxHashMap;
use std::{cell::RefCell, iter::successors, rc::Rc};

/// The result of [`Expansion::new`].
struct CacheEntry {
    expansion: Option<Rc<Expansion>>,
    accuracy: f64,
}

#[derive(Clone, Copy, Debug)]
struct Cell {
    n0: [f64; 2],
    rho: f64,
    z0: [f64; 2],
    h: f64,
}

impl Cell {
    fn key(&self) -> [u64; 6] {
        let Self { n0, rho, z0, h } = self;
        // -0.0 is replaced with 0.0.
        [n0[0], n0[1], *rho, z0[0], z0[1], *h].map(|x| (x + 0.0).to_bits())
    }

    /// Returns an interval whose supremum is an upper bound of log|f| for |n - n₀| ≤ `rho`
    /// and |z - z₀| ≤ r. The supremum is +∞ if no bound is found.
    fn ln_bound(&self, f: QuaternaryComplexOp, rho: f64, r: f64) -> Interval {
        let [n, z] = [(self.n0, rho), (self.z0, r)].map(|(x, r)| {
            let [re, im] = x.map(i);
            Complex::new(re, im) + Complex::square(i(r))
        });
        let bound = match f {
            QuaternaryComplexOp::ExpIntegralE => exp_integral::ln_bound(n, z),
            _ => bounds::ln_bound_for_expansion(f, n, z),
        };
        interval!(f64::NEG_INFINITY, bound).unwrap()
    }

    /// Returns the values from which bₖ(s) are calculated for n = n₀ + ρ s.
    fn values(&self, f: QuaternaryComplexOp, s: &Acb) -> [Acb; 2] {
        let n = s.mul_add(self.rho, self.n0);
        match f {
            QuaternaryComplexOp::ExpIntegralE => exp_integral::initial_values(&n, self.z0),
            _ => recurrence::initial_values(f, &n, self.z0),
        }
    }
}

/// An expansion of f / 2^`exponent`, where |f| is about 2^`exponent` around (n₀, z₀).
#[derive(Debug)]
struct Expansion {
    cell: Cell,
    exponent: i32,
    /// cⱼₖ for each j and k.
    rows: Vec<Vec<Disk>>,
    /// An upper bound of the error.
    error: f64,
}

impl Expansion {
    /// Expands f with an error of about `accuracy` relative to 2^`exponent` if possible.
    /// Returns [`None`] if the error is large.
    fn new(f: QuaternaryComplexOp, cell: Cell, accuracy: f64) -> Option<Self> {
        let Cell { n0, rho, z0, h } = cell;
        let [n0_disk, z0_disk] = [n0, z0].map(point);
        let r = radius(f, n0, z0_disk.mig());
        if h > 0.5 * r {
            return None;
        }

        let center = cell.values(f, &Acb::new());
        // Returns bₖ(s) / 2^`exponent` for n = n₀ + ρ s, where `values` are given
        // by `Cell::values`.
        let coefficients = |n: Disk, values: &[Acb; 2], exponent: i32, h: f64, terms: usize| {
            let values = values.each_ref().map(|v| v.mul_pow2(-exponent).into());
            match f {
                QuaternaryComplexOp::ExpIntegralE => {
                    exp_integral::taylor_coefficients(n, z0_disk, h, values, terms)
                }
                _ => recurrence::taylor_coefficients(f, n, z0_disk, h, values, terms),
            }
        };
        let exponent = {
            let k = center[0].log2_mag().max(center[1].log2_mag()).trunc();
            if k.is_nan() || k.abs() > f64::from(Scaled::<2>::MAX_EXPONENT) {
                return None;
            }
            // |f(z₀)| can be much smaller than |f| around z₀.
            let b = coefficients(n0_disk, &center, k as i32, h, 2)?;
            (k + (b[0].mag() + b[1].mag()).log2()).round()
        };
        let ln_m = |rho: f64, r: f64| cell.ln_bound(f, rho, r) - i(exponent) * Interval::LN_2;
        let exponent = exponent as i32;
        let (terms, error_t) = number_of_terms(h, r, ln_m(rho, r), accuracy)?;
        let (nodes, error_s) = number_of_nodes(rho, |r| ln_m(r, 2.0 * h), accuracy)?;
        let mut error = error_s + error_t;
        if error.sup().is_nan() || error.sup() > MAX_ERROR {
            return None;
        }

        let mut rows = if nodes == 1 {
            vec![coefficients(n0_disk, &center, exponent, h, terms)?]
        } else {
            // The nodes are s = ωᵐ⁺¹ᐟ² for ω = e^(2 i π / N), so that n is not near the integers,
            // at which Kₙ(z) and Yₙ(z) are harder to evaluate.
            let roots = roots_of_unity(2 * nodes);
            // f_conj(n)(z) = conj(fₙ(z)) for z > 0.
            let is_real = n0[1] == 0.0 && z0[1] == 0.0 && z0[0] > 0.0;
            let values = (0..if is_real { nodes / 2 } else { nodes })
                .map(|m| cell.values(f, &roots[2 * m + 1]))
                .collect::<Vec<_>>();
            let roots = roots.into_iter().map(Disk::from).collect::<Vec<_>>();
            let columns = values
                .iter()
                .enumerate()
                .map(|(m, v)| {
                    let n = n0_disk + roots[2 * m + 1] * rho;
                    coefficients(n, v, exponent, h, terms)
                })
                .collect::<Option<Vec<_>>>()?;
            cauchy_integrals(&columns, &roots)
        };
        // Negligible terms are omitted.
        for c in &mut rows {
            while let Some(last) = c.pop_if(|last| last.mag() <= 1e-4 * accuracy) {
                error += i(last.mag());
            }
        }
        while rows.pop_if(|c| c.is_empty()).is_some() {}
        let error = error.sup();
        error.is_finite().then_some(Self {
            cell,
            exponent,
            rows,
            error,
        })
    }

    /// Returns the model of f over a box. The box must be in the cell, or its complex conjugate
    /// must be if `is_reflected` is `true`.
    fn eval(&self, n: TaylorModel<2>, z: TaylorModel<2>, is_reflected: bool) -> Scaled<2> {
        let conj = |x: Disk| if is_reflected { x.conj() } else { x };
        let Cell { n0, rho, z0, h } = self.cell;
        let variable = |x: TaylorModel<2>, x0: [f64; 2], r: f64| {
            if r == 0.0 {
                TaylorModel::from(0.0)
            } else {
                (x + -conj(point(x0))) * r.recip()
            }
        };
        let s = variable(n, n0, rho);
        let t = variable(z, z0, h);
        let zero = TaylorModel::from(0.0);
        let sum = self.rows.iter().rev().fold(zero, |sum, c| {
            sum * s + c.iter().rev().fold(zero, |sum, &c| sum * t + conj(c))
        });
        Scaled {
            model: sum + Disk::disk(i(self.error)),
            exponent: self.exponent,
        }
    }
}

/// The maximum number of expansions in the cache.
const CACHE_CAPACITY: usize = 16384;

/// The accuracy of the expansions for wide boxes.
const COARSE_ACCURACY: f64 = 1e-6;

/// The accuracy of the expansions for narrow boxes.
const FINE_ACCURACY: f64 = 1e-15;

/// The maximum error of the expansions.
const MAX_ERROR: f64 = 1e-2;

/// The maximum value of ρ.
const MAX_RHO: f64 = 1.0;

/// The maximum number of terms in t.
const MAX_TERMS: f64 = 128.0;

/// The minimum value of ρ, unless n is nearly a constant.
const MIN_RHO: f64 = 1.0 / 1024.0;

/// The candidates for the number of the nodes N, which must be even.
const NODES: [usize; 7] = [12, 16, 20, 24, 32, 40, 48];

/// The candidates for R; see [`number_of_nodes`].
const RADII: [f64; 7] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0];

/// The number of terms in t for which r and h are chosen. Larger cells need more terms.
const TERMS: f64 = 28.0;

/// Returns approximations of cⱼₖ for j < N and each k. `columns` are bₖ(s) for s = ωᵐ⁺¹ᐟ²
/// and m < N, or m < N/2 if bₖ(conj(s)) = conj(bₖ(s)), where ω = e^(2 i π / N).
/// `roots` are ω⁰, ω¹ᐟ², …, and ωᴺ⁻¹ᐟ².
fn cauchy_integrals(columns: &[Vec<Disk>], roots: &[Disk]) -> Vec<Vec<Disk>> {
    let nodes = roots.len() / 2;
    let b = |m: usize, k: usize| match columns.get(m) {
        Some(b) => b[k],
        _ => columns[nodes - 1 - m][k].conj(),
    };
    let integral = |j: usize, k: usize| {
        let sum = (0..nodes).fold(Disk::from(0.0), |sum, m| {
            sum + b(m, k) * roots[j * (2 * m + 1) % (2 * nodes)].conj()
        });
        sum / nodes as f64
    };
    let terms = columns[0].len();
    (0..nodes)
        .map(|j| (0..terms).map(|k| integral(j, k)).collect())
        .collect()
}

/// Returns the maximum value of h for which about [`TERMS`] terms in t give `accuracy`.
fn cell_size(f: QuaternaryComplexOp, n: [f64; 2], abs_z: f64, accuracy: f64) -> f64 {
    let a = growth_rate(f, n, abs_z);
    let r = radius(f, n, abs_z);
    // For this h, the truncation error in `radius` is equal to `accuracy`.
    let h = r * ((accuracy.ln() - a * r) / TERMS).exp();
    // r is nearly constant over the cell if h ≤ r / 4.
    let h = h.min(0.25 * r);
    if f == QuaternaryComplexOp::ExpIntegralE && n[0] > 0.0 {
        // The rounding errors of the recurrence grow by a factor of about
        // (1 + h / |z|)^Re(n) ≤ e^(h Re(n) / |z|). Limiting them to less than 1e-10 would require
        // too many cells.
        h.min((accuracy.max(1e-10) / f64::EPSILON).ln() * abs_z / n[0])
    } else {
        h
    }
}

/// Returns the center of `x`.
fn coordinates(x: Disk) -> [f64; 2] {
    TaylorModel::<2>::from(x).center()
}

/// Returns the model of fₙ(z), or [`None`] if the box is too wide. At the center of the box,
/// Re(z) must be nonnegative for the Bessel functions, and Im(z) must be nonnegative for Eₙ(z)
/// if Re(z) is negative, unless n = 0, -1, -2, ….
pub(super) fn expansion(
    f: QuaternaryComplexOp,
    n: TaylorModel<2>,
    z: TaylorModel<2>,
) -> Option<Scaled<2>> {
    thread_local! {
        static CACHE: RefCell<FxHashMap<(QuaternaryComplexOp, [u64; 6]), CacheEntry>> =
            RefCell::default();
    }

    // K₋ₙ(z) = Kₙ(z) (DLMF 10.27.3).
    let n = if f == QuaternaryComplexOp::BesselK && n.center()[0] < 0.0 {
        -n
    } else {
        n
    };
    // f_conj(n)(conj(z)) = conj(fₙ(z)) unless z is on the branch cut.
    let is_reflected = {
        let [x, y] = z.center();
        y < 0.0 || y == 0.0 && x > 0.0 && n.center()[1] < 0.0
    };
    let [n_range, z_range] = [n, z].map(|x| {
        let x = x.range();
        if is_reflected {
            x.conj()
        } else {
            x
        }
    });
    let (abs_n, abs_z) = (n_range.center().mag(), z_range.center().mig());
    let n_center = coordinates(n_range);
    let r = radius(f, n_center, abs_z);
    let target = target_error(n, z * r.recip());

    let accuracy = if target >= COARSE_ACCURACY {
        COARSE_ACCURACY
    } else {
        FINE_ACCURACY
    };
    let n_point = nearly_point(n_range, abs_n.max(1.0));
    let (z0, h) = {
        let h = cell_size(f, n_center, abs_z, accuracy)
            .log2()
            .floor()
            .exp2();
        [h, 2.0 * h]
            .into_iter()
            .find_map(|h| side_of_cell(z_range, h))?
    };
    let n_cells = n_point.map_or_else(
        || {
            successors(Some(MAX_RHO), |rho| Some(0.5 * rho))
                .take_while(|&rho| rho >= MIN_RHO)
                .filter_map(|rho| side_of_cell(n_range, rho))
                .collect()
        },
        |c| vec![c],
    );
    let mut best: Option<Rc<Expansion>> = None;
    for (n0, rho) in n_cells {
        let cell = Cell { n0, rho, z0, h };
        let e = CACHE.with_borrow_mut(|cache| {
            if cache.len() >= CACHE_CAPACITY {
                cache.clear();
            }
            let new = || CacheEntry {
                expansion: Expansion::new(f, cell, accuracy).map(Rc::new),
                accuracy,
            };
            let entry = cache.entry((f, cell.key())).or_insert_with(new);
            if entry.accuracy > accuracy {
                *entry = new();
            }
            entry.expansion.clone()
        });
        let Some(e) = e else {
            continue;
        };
        let is_accurate = e.error <= 10.0 * accuracy;
        if best.as_ref().is_none_or(|best| e.error < best.error) {
            best = Some(e);
        }
        if is_accurate {
            break;
        }
    }
    Some(best?.eval(n, z, is_reflected))
}

/// Returns a such that |fₙ(z)| changes by a factor of at most about e^(a d) if the change of z
/// is at most d, where n = x + i y.
fn growth_rate(f: QuaternaryComplexOp, [x, y]: [f64; 2], abs_z: f64) -> f64 {
    // |fₙ'(z)| is at most about (1 + |n| / |z|) |fₙ(z)|, except around the zeros of fₙ(z).
    // For Eₙ(z), it hardly depends on x if x > 0.
    let abs_n = if f == QuaternaryComplexOp::ExpIntegralE && x > 0.0 {
        y.abs()
    } else {
        f64::hypot(x, y)
    };
    1.0 + abs_n / abs_z
}

/// Returns x₀ and r if `x` is in the disk of radius r centered at x₀, where r is negligible
/// compared with `scale`, and is 0 or a power of 2.
fn nearly_point(x: Disk, scale: f64) -> Option<([f64; 2], f64)> {
    if x.rad() > 1e-14 * scale {
        return None;
    }
    let x0 = coordinates(x);
    if x.rad() == 0.0 {
        return Some((x0, 0.0));
    }
    let min_r = (x - point(x0)).mag();
    let r = min_r.log2().ceil().max(-1000.0).exp2();
    // The logarithm can be rounded down.
    Some((x0, if r < min_r { 2.0 * r } else { r }))
}

/// Returns N and an upper bound of the error due to the trapezoidal rule and the omission
/// of the terms for j ≥ N. The supremum of `ln_m(R)` must be at least log M, where |f| ≤ M
/// for |n - n₀| ≤ R and |z - z₀| ≤ 2 h. If N = 1, c₀ₖ = bₖ(0) are used instead.
fn number_of_nodes(
    rho: f64,
    ln_m: impl Fn(f64) -> Interval,
    accuracy: f64,
) -> Option<(usize, Interval)> {
    if rho == 0.0 {
        return Some((1, I_ZERO));
    }
    // |bₖ(s)| ≤ M / 2ᵏ for |n - n₀| ≤ R, and the sum of them over k is at most 2 M.
    // Hence the sum of |cⱼₖ| for j ≥ N is at most 2 M (ρ / R)ᴺ / (1 - ρ / R). So is the sum
    // of the errors due to the trapezoidal rule, which are ±cⱼₖ for j ≥ N added to cₘₖ for m < N.
    let bounds = RADII.map(|r| (i(rho) / i(r), ln_m(r)));
    let error = |nodes: usize| {
        bounds
            .iter()
            .filter(|(q, _)| q.sup() < 1.0)
            .map(|&(q, ln_m)| {
                const_interval!(4.0, 4.0) * exp(ln_m + i(nodes as f64) * ln(q)) / (I_ONE - q)
            })
            .min_by(|x, y| x.sup().total_cmp(&y.sup()))
    };
    let nodes = if rho < MIN_RHO {
        1
    } else {
        let is_sufficient = |&&n: &&usize| error(n).is_some_and(|e| e.sup() <= accuracy);
        *NODES.iter().find(is_sufficient).or(NODES.last())?
    };
    Some((nodes, error(nodes)?))
}

/// Returns the number of terms in t and an upper bound of the sum of the rest, or [`None`] if it is
/// too large. The supremum of `ln_m` must be at least log M, where |f| ≤ M for |s| ≤ 1
/// and |z - z₀| ≤ r.
fn number_of_terms(h: f64, r: f64, ln_m: Interval, accuracy: f64) -> Option<(usize, Interval)> {
    // The sum of the terms for k ≥ K is at most M (h / r)ᴷ / (1 - h / r).
    let q = i(h) / i(r);
    let terms = ((ln_m.sup() - accuracy.ln()) / (r / h).ln())
        .ceil()
        .max(1.0);
    if terms.is_nan() || terms > MAX_TERMS {
        return None;
    }
    let error = exp(ln_m + i(terms) * ln(q)) / (I_ONE - q);
    Some((terms as usize, error))
}

fn point(x: [f64; 2]) -> Disk {
    Disk::new(x[0], x[1], 0.0)
}

/// Returns r for [`number_of_terms`], which is at most |z| / 2 since z = 0 can be a singularity.
fn radius(f: QuaternaryComplexOp, n: [f64; 2], abs_z: f64) -> f64 {
    // The truncation error relative to |fₙ(z)| is about e^(a r) (h / r)ᴷ, where a is given by
    // `growth_rate`, and K is `TERMS`. It is the smallest for r = K / a.
    (TERMS / growth_rate(f, n, abs_z)).min(0.5 * abs_z)
}

/// Returns x₀ and r if `x` is in the disk of radius r centered at x₀, where x₀ is the point
/// closest to `x` whose coordinates are multiples of r.
fn side_of_cell(x: Disk, r: f64) -> Option<([f64; 2], f64)> {
    let x0 = coordinates(x).map(|x| (x / r).round() * r);
    ((x - point(x0)).mag() <= r).then_some((x0, r))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::number;
    use itertools::Itertools;
    use QuaternaryComplexOp::*;

    #[test]
    fn expansion_large_order() {
        let xs = [number(900.0, 1.0), number(5.2, 3.3)];
        let [n, z] = TaylorModel::variables(xs);
        let w = expansion(ExpIntegralE, n, z).unwrap();
        let (_, abs) = w.eval(xs);
        // The rounding errors of the recurrence are limited by `cell_size`.
        assert!(abs.wid() < 1e-12 * abs.mag(), "{abs:?}");
    }

    #[test]
    fn expansion_values() {
        for (f, n0, rho, z0, h) in [
            (BesselI, [-3.5, 2.0], 0.5, [6.0, 7.0], 1.0),
            (BesselJ, [0.5, 1.0], 0.5, [8.0, 3.0], 1.0),
            (BesselK, [1.0, 0.0], 0.5, [5.0, 0.0], 1.0),
            (BesselY, [-1.5, -2.0], 0.5, [9.0, 1.0], 1.0),
            // The error is estimated by `large_order`.
            (BesselY, [5.0, 20.0], 1.0, [2.0, 0.0], 0.125),
            // n is a constant.
            (BesselJ, [0.25, 0.0], 0.0, [3.0, 4.0], 1.0),
            (ExpIntegralE, [0.5, 1.0], 0.5, [3.0, 4.0], 1.0),
            (ExpIntegralE, [2.0, 0.0], 0.5, [5.0, 0.0], 1.0),
            (ExpIntegralE, [100.0, 1.0], 0.5, [30.0, 15.0], 2.0),
            // z₀ is on the branch cut.
            (ExpIntegralE, [-1.5, 0.0], 0.5, [-6.0, 0.0], 1.0),
        ] {
            let cell = Cell { n0, rho, z0, h };
            for accuracy in [1e-15, 1e-5] {
                let e = Expansion::new(f, cell, accuracy).unwrap();
                let max_error = 10.0 * accuracy + 1e-12;
                let points = [[0.0, 0.0], [0.75, 0.5], [-0.5, 0.75], [0.25, -0.875]];
                for (s, t) in points.into_iter().cartesian_product(points) {
                    let n = [n0[0] + rho * s[0], n0[1] + rho * s[1]];
                    let z = [z0[0] + h * t[0], z0[1] + h * t[1]];
                    if z[0] < 0.0 && z[1] < 0.0 {
                        // The expansion gives the analytic continuation from above the branch cut.
                        continue;
                    }
                    let point = Cell {
                        n0: n,
                        rho: 0.0,
                        z0: z,
                        h: 0.0,
                    };
                    let [w, _] = point.values(f, &Acb::new());
                    let [n, z] = [n, z].map(|x| number(x[0], x[1]));
                    let [n_model, z_model] = TaylorModel::variables([n, z]);
                    let (v, _) = e.eval(n_model, z_model, false).eval([n, z]);
                    for (x, y) in [(w.real(), v.re), (w.imag(), v.im)] {
                        let x = x.to_interval();
                        assert!(!x.disjoint(y), "{f:?}, {n:?}, {z:?}: {x:?}, {y:?}");
                        let error = y.rad() / f64::from(e.exponent).exp2();
                        assert!(error < max_error, "{f:?}, {n:?}, {z:?}: {error}");
                    }
                }
            }
        }
    }

    #[test]
    fn expansion_number_of_nodes() {
        // For f = eⁿ, |f| ≤ e^R if |n| ≤ R, and cⱼ₀ = ρʲ / j!.
        for (rho, accuracy) in [(0.5, 1e-15), (2.0, 1e-3), (2.0, 1e-15)] {
            let (nodes, error) = number_of_nodes(rho, i, accuracy).unwrap();
            let c = (1..=nodes).fold(1.0, |c, j| c * rho / j as f64);
            assert!(2.0 * c <= error.sup() && error.sup() <= accuracy);
        }
    }
}
