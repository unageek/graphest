//! The log-gamma function log Γ(z) and its derivatives ψ(z) and ψ⁽ⁿ⁾(z)
//! for complex z.

use crate::{
    arb_interval_set_ops::{
        atan2, cached, cos, cosh, exp, is_pole_free, ln, sin, sinh, split_at_gamma_pole, tanh,
        Cache,
    },
    ast::ComplexPart,
    interval_set::{Site, TupperIntervalSet},
    interval_set_ops::{
        complex::{
            arithmetic::{recip_min, split_interval, Complex},
            disk::Disk,
            gamma::{outside_poles, Expansion, HALF_LN_TAU},
            im_tanh, ln_hypot, re_tanh, I_ONE_HALF, MAX_TO_INF, POSITIVE,
        },
        i, I_ONE, I_ZERO,
    },
};
use inari::{const_interval, interval, DecInterval, Decoration, Interval};
use std::{cell::RefCell, f64::consts::TAU, ops::Mul};

impl TupperIntervalSet {
    /// Evaluates `part` of log Γ(x + i y), where x is `self`.
    pub fn ln_gamma_part(&self, y: &Self, site: Option<Site>, part: ComplexPart) -> Self {
        if self.iter().all(|x| x.x.inf() > 0.0) {
            if let Some(w) = Self::part_from_real_fn(|| self.ln_gamma(), &[y], part) {
                return w;
            }
        }
        match part {
            ComplexPart::Abs => unreachable!(),
            ComplexPart::Im => self.im_ln_gamma(y, site),
            ComplexPart::Re => Self::map_n([self, y], None, |[x, y]| {
                outside_poles([Complex::new(x, y)], |[z]| ln_gamma(z.re, z.im.abs()).re)
            }),
        }
    }

    /// Evaluates `part` of ψ⁽ⁿ⁾(x + i y), where n is `self`.
    pub fn polygamma_part(
        &self,
        x: &Self,
        y: &Self,
        site: Option<Site>,
        part: ComplexPart,
    ) -> Self {
        Self::part_from_real_fn(|| self.polygamma(x, site), &[y], part).unwrap_or_else(|| {
            Self::map_n([self, x, y], None, |[n, x, y]| {
                outside_poles([Complex::new(x, y)], |[z]| match part {
                    ComplexPart::Abs => abs_polygamma(n.inf(), z),
                    _ => polygamma(n.inf(), z).part(part),
                })
            })
        })
    }

    /// Evaluates Im(log Γ(x + i y)), where x is `self`.
    ///
    /// The branch cut is (-∞, 0), on which log Γ is continuous from above.
    fn im_ln_gamma(&self, y: &Self, site: Option<Site>) -> Self {
        Self::map_n([self, y], site, |[x, y]| {
            let dec = if y.contains(0.0) && !is_pole_free(x) {
                Decoration::Trv
            } else if x.inf() >= 0.0 || !y.contains(0.0) {
                Decoration::Com
            } else if y.inf() == 0.0 {
                Decoration::Dac
            } else {
                Decoration::Def
            };
            if y == I_ZERO {
                let [v0, v1] = im_ln_gamma_on_axis(x);
                return ([v0, v1, Interval::EMPTY], dec);
            }
            let below = if y.inf() < 0.0 {
                -ln_gamma(x, (-y).intersection(POSITIVE)).im
            } else {
                Interval::EMPTY
            };
            let above = if y.sup() > 0.0 {
                ln_gamma(x, y.intersection(POSITIVE)).im
            } else if y.sup() == 0.0 {
                let [v0, v1] = im_ln_gamma_on_axis(x);
                v0.convex_hull(v1)
            } else {
                Interval::EMPTY
            };
            ([below, above, Interval::EMPTY], dec)
        })
    }
}

const FROM_HALF: Interval = const_interval!(0.5, f64::INFINITY);

/// log(π).
const LN_PI: Interval = const_interval!(1.1447298858494002, 1.1447298858494004);

const UP_TO_HALF: Interval = const_interval!(f64::NEG_INFINITY, 0.5);

/// Returns an enclosure of |ψ⁽ⁿ⁾(`z`)|, where `z` must contain a point at which ψ⁽ⁿ⁾ is defined.
fn abs_polygamma(n: f64, z: Complex) -> Interval {
    let abs = polygamma(n, z).abs();
    let x = z.re.mid();
    if x >= 0.5 || (abs.inf() > 0.0 && abs.sup() < f64::INFINITY) {
        return abs;
    }
    // Near a pole, the enclosures of the parts of ψ⁽ⁿ⁾(z) can be unbounded. Let -m be the pole
    // closest to z, and let ζ = z + m. Then ψ⁽ⁿ⁾(z) = (-1)ⁿ⁺¹ n! / ζⁿ⁺¹ + r, where
    // r = ψ⁽ⁿ⁾(1 + ζ) + (-1)ⁿ (ψ⁽ⁿ⁾(1 - z) - ψ⁽ⁿ⁾(1 - ζ)) (DLMF 5.5.2, 5.15.5),
    // so n! / |ζ|ⁿ⁺¹ - |r| ≤ |ψ⁽ⁿ⁾(z)| ≤ n! / |ζ|ⁿ⁺¹ + |r|.
    let one = Complex::ONE;
    let zeta = z + one * i(-x.round());
    let d = polygamma(n, one - z) - polygamma(n, one - zeta);
    let r = polygamma(n, one + zeta) + if n % 2.0 == 0.0 { d } else { -d };
    let ln_factorial = ln_gamma_and_digamma(one * i(n + 1.0))[0].re;
    let pole_term = exp(ln_factorial - i(n + 1.0) * ln(zeta.abs()));
    abs.intersection(pole_term + const_interval!(-1.0, 1.0) * r.abs())
}

/// Returns an enclosure of g over [a, b], where `g0`, `g1`, `slope`, and `len` are
/// enclosures of g(a), g(b), and g'(\[a, b\]) and an upper bound of b - a.
fn between(g0: Interval, g1: Interval, slope: Interval, len: f64) -> Interval {
    if slope.inf() >= 0.0 || slope.sup() <= 0.0 {
        return g0.convex_hull(g1);
    }
    if !slope.is_common_interval() || len == f64::INFINITY {
        return Interval::ENTIRE;
    }
    // Let -p ≤ g' ≤ q. The lower bound is the value at which the line through (a, g(a))
    // with slope -p and the line through (b, g(b)) with slope q intersect, and the upper bound
    // is that for the slopes q and -p.
    let [p, q] = [-slope.inf(), slope.sup()].map(i);
    let t = q / (p + q);
    let e = t * p * i(len);
    let inf = t * g0 + (I_ONE - t) * g1 - e;
    let sup = (I_ONE - t) * g0 + t * g1 + e;
    interval!(inf.inf(), sup.sup()).unwrap()
}

/// Returns an enclosure of a convex function f over [t₀, t₁], where `f0` and `f1` are enclosures
/// of f and f' at t₀ and t₁, and `len` is an upper bound of t₁ - t₀.
fn convex(f0: [Interval; 2], f1: [Interval; 2], len: f64) -> Interval {
    let [[f0, df0], [f1, df1]] = [f0, f1];
    let slope = interval!(df0.inf(), df1.sup()).unwrap();
    let inf = if slope.inf() >= 0.0 {
        f0.inf()
    } else if slope.sup() <= 0.0 {
        f1.inf()
    } else {
        between(f0, f1, slope, len).inf()
    };
    interval!(inf, f0.sup().max(f1.sup())).unwrap()
}

/// Returns f(xᵢ, yⱼ), where \[x₀, x₁\] and \[y₀, y₁\] are the [`endpoints`] of `x` and `y`.
fn corners<T: Copy>(x: Interval, y: Interval, f: impl Fn(Interval, Interval) -> T) -> [[T; 2]; 2] {
    let [x0, x1] = endpoints(x);
    let [y0, y1] = endpoints(y);
    let at = |x: Interval| {
        let bottom = f(x, y0);
        [bottom, if y1 == y0 { bottom } else { f(x, y1) }]
    };
    let left = at(x0);
    [left, if x1 == x0 { left } else { at(x1) }]
}

/// Returns an enclosure of ψ(x + i y), where y ≥ 0.
pub(super) fn digamma(x: Interval, y: Interval) -> Complex {
    let mut w = Complex::EMPTY;
    if x.sup() >= 0.5 {
        w = digamma_right(x.intersection(FROM_HALF), y);
    }
    if x.inf() < 0.5 {
        // ψ(z) = ψ(1 - z) - π cot(π z) (DLMF 5.5.4).
        let x = x.intersection(UP_TO_HALF);
        w = w.convex_hull(digamma_right(I_ONE - x, y).conj() - pi_cot(x, y));
    }
    w
}

/// Does the same as [`digamma`] for x ≥ 1/2.
fn digamma_right(x: Interval, y: Interval) -> Complex {
    let [[w00, w01], [w10, w11]] =
        corners(x, y, |x, y| ln_gamma_and_digamma(Complex::new(x, y))[1]);
    // Let z = x + i y. Im(ψ'(z)) = -∑ₖ 2 (x + k) y / |z + k|⁴ ≤ 0 (DLMF 5.15.1).
    // Re(ψ'(z)) is harmonic, tends to 0 as z → ∞, and is π² sech²(π y) / 2 > 0 for x = 1/2
    // (DLMF 5.15.6), so it is nonnegative by the minimum principle. Therefore, Re(ψ(z)) is
    // increasing in x and y, and Im(ψ(z)) is decreasing in x and increasing in y.
    Complex::new(
        interval!(w00.re.inf(), w11.re.sup()).unwrap(),
        interval!(w10.im.inf().max(0.0), w01.im.sup()).unwrap(),
    )
}

/// Returns the intervals that consist of the endpoints of `x`, where ±[[`f64::MAX`], ∞]
/// stands for ±∞.
fn endpoints(x: Interval) -> [Interval; 2] {
    [x.inf(), x.sup()].map(|x| {
        if x == f64::INFINITY {
            MAX_TO_INF
        } else if x == f64::NEG_INFINITY {
            -MAX_TO_INF
        } else {
            i(x)
        }
    })
}

/// Returns enclosures of ∑ₖ (`c` / (`w` + k))ᵖ and ∑ₖ (`c` / (`w` + k))ᵖ⁺¹ for k = 0, 1, …,
/// where p is an integer greater than 1, Re(w) ≥ 1/2, and c > 0.
fn hurwitz_zeta(p: f64, mut w: Disk, c: f64) -> [Disk; 2] {
    // B₂ⱼ / (2j)! for j = 1, …, 9.
    const C: [f64; 9] = [
        1.0 / 12.0,
        -1.0 / 720.0,
        1.0 / 30240.0,
        -1.0 / 1209600.0,
        1.0 / 47900160.0,
        -691.0 / 1307674368000.0,
        1.0 / 74724249600.0,
        -3617.0 / 10670622842880000.0,
        43867.0 / 5109094217170944000.0,
    ];

    let mut sums = [Disk::from(0.0); 2];
    loop {
        let Some(recip_w) = w.recip() else {
            return [Disk::ENTIRE; 2];
        };
        let t = recip_w * c;
        let tp = power(t, p, Disk::sqr);
        let terms = [tp, tp * t];
        // Upper bounds of the sums of the rest; see `hurwitz_zeta_bound`. They cannot be less
        // than about 10⁻¹⁵³. After the terms overflow, the bounds of |sums| can be NaN, for which
        // the loop must end.
        let factor = w.centered() * Interval::FRAC_PI_2.sup() + Disk::from(1.0);
        let rest = terms.map(|t| (t * factor).centered());
        if !(0..2).any(|i| rest[i].rad() > 1e-17 * sums[i].mag() + 1e-130) {
            return [0, 1].map(|i| sums[i] + rest[i]);
        }
        if w.mig() >= 10.0 + p {
            // By the Euler–Maclaurin formula (DLMF 2.10.1), the sum of the rest is
            // tᵖ (w / (p - 1) + 1/2 + ∑ⱼ Cⱼ (p)₂ⱼ₋₁ / w^(2j-1) + e), where
            // |e| ≤ |B₁₈| / 18! (p)₁₈ ∫₀^∞ |w|ᵖ / |w + k|^(p+18) dk (DLMF 24.9.1)
            //     ≤ π/2 |C₉| (p)₁₈ / |w|¹⁷.
            let u = recip_w.sqr();
            let coefs = C.map(|c| Disk::rounded(c, 0.0, 0.0));
            return [0, 1].map(|i| {
                let p = p + i as f64;
                // (p)₂ⱼ₋₁ / w^(2j-1), where (p)₋₁ = 1 / (p - 1).
                let mut r = w / (p - 1.0);
                let mut sum = r + Disk::from(0.5);
                for (j, c) in (1..).zip(coefs) {
                    let k = p + f64::from(2 * j - 3);
                    r = r * u * k * (k + 1.0);
                    sum = sum + r * c;
                }
                let e = coefs[8] * r * (p + 17.0) * Interval::FRAC_PI_2.sup();
                sums[i] + terms[i] * (sum + e.centered())
            });
        }
        sums = [0, 1].map(|i| sums[i] + terms[i]);
        w = w + Disk::from(1.0);
    }
}

/// Returns an upper bound of |∑ₖ (`c` / (`z` + k))ᵖ| for k = 0, 1, …, where p is an integer
/// greater than 1. It is +∞ if `z` contains a pole of Γ.
pub(super) fn hurwitz_zeta_bound(p: f64, z: Complex, c: f64) -> Interval {
    // Let z = x + i y. If x ≥ 0, |z + k|² ≥ |z|² + k², so the sum of |z + k|⁻ᵖ is at most
    // |z|⁻ᵖ + ∫₀^∞ (|z|² + k²)^(-p/2) dk ≤ |z|⁻ᵖ + π/2 |z|¹⁻ᵖ. Otherwise, it is at most
    // the maximum of |z + k|⁻ᵖ = ((x + k)² + y²)^(-p/2) plus its integral over k ∈ ℝ,
    // which are at most |y|⁻ᵖ and π |y|¹⁻ᵖ.
    let (r, integral) = if z.re.inf() >= 0.0 {
        (z.abs(), Interval::FRAC_PI_2)
    } else {
        (z.im.abs(), Interval::PI)
    };
    let c = i(c);
    let t = c * recip_min(r);
    power(t, p - 1.0, Interval::sqr) * (t + integral * c)
}

/// Returns enclosures of Im(log Γ(`x`)) for x > p and for x < p if `x` contains exactly one pole p
/// and it is in the interior, or an enclosure of Im(log Γ(`x`)) and an empty interval otherwise.
fn im_ln_gamma_on_axis(x: Interval) -> [Interval; 2] {
    if x.is_singleton() && !is_pole_free(x) {
        return [Interval::EMPTY; 2];
    }
    // Im(log Γ(x)) = π min(⌊x⌋, 0) unless x is a pole.
    let on = |x: Interval| {
        let max = i(x.sup().ceil().min(1.0)) - I_ONE;
        Interval::PI * interval!(x.inf().floor().min(0.0), max.sup()).unwrap()
    };
    match split_at_gamma_pole(x)[..] {
        [left, right] => [on(right), on(left)],
        _ => [on(x), Interval::EMPTY],
    }
}

/// Returns an enclosure of the limit of log Γ(`x` + i t) as t → `y`⁺, where y ≥ 0.
pub(super) fn ln_gamma(x: Interval, y: Interval) -> Complex {
    thread_local! {
        static CACHE: Cache<[Interval; 2], Complex> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, [x, y], || {
        let mut w = Complex::EMPTY;
        if x.sup() >= 0.5 {
            w = ln_gamma_right(x.intersection(FROM_HALF), y);
        }
        if x.inf() < 0.5 {
            w = w.convex_hull(ln_gamma_left(x.intersection(UP_TO_HALF), y));
        }
        w
    })
}

/// Returns enclosures of log Γ(`z`) and ψ(`z`), where Re(z) ≥ 1/2 and Im(z) ≥ 0.
/// The parts of `z` must be those returned by [`endpoints`] or almost as narrow as them.
fn ln_gamma_and_digamma(z: Complex) -> [Complex; 2] {
    thread_local! {
        static CACHE: Cache<Complex, [Complex; 2]> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, z, || ln_gamma_and_digamma_impl(z))
}

fn ln_gamma_and_digamma_impl(z: Complex) -> [Complex; 2] {
    let abs = z.abs();
    let [ln_gamma, psi] = if abs.sup() > 1e100 {
        // log Γ(z) = (z - 1/2) (log(z) - 1) + (log(2π) - 1)/2 + e₁ and ψ(z) = log(z) + e₂,
        // where |e₁| and |e₂| are less than 10⁻⁹⁹ (DLMF 5.11.1, 5.11.2, §5.11(ii)).
        let ln = z.ln();
        let e = Complex::square(i(1e-99));
        let half = Complex::ONE * I_ONE_HALF;
        let c = Complex::ONE * HALF_LN_TAU - half;
        [(z - half) * (ln - Complex::ONE) + c + e, ln + e]
    } else {
        let g = Expansion::stirling(z.into());
        let mut w = g.f.ln().map_or(Complex::ENTIRE, |ln_f| (g.l + ln_f).into());
        if abs.sup() < 20.0 {
            // The principal value of log(f), where f = 1 for |z| ≥ 10, can differ by a multiple
            // of 2πi from that for which log Γ(z) = l + log(f), while
            // |log Γ(z) - (z - 1/2) log(z) + z - log(2π)/2| ≤ 1 / (6 |z|) ≤ 1/3
            // (DLMF 5.11.1, §5.11(ii)).
            let [x, y] = [z.re, z.im].map(|x| x.mid());
            let im = y * (x.hypot(y).ln() - 1.0) + (x - 0.5) * y.atan2(x);
            let k = ((im - w.im.mid()) / TAU).round();
            w.im += Interval::TAU * i(k);
        }
        [w, g.s.into()]
    };
    if z.im == I_ZERO {
        [ln_gamma, psi].map(|w| Complex::new(w.re, I_ZERO))
    } else {
        [ln_gamma, psi]
    }
}

/// Returns an enclosure of log Γ(x + i y) over \[x₀, x₁\] × \[y₀, y₁\], where y₀ ≥ 0.
/// `re(j)` must return an enclosure of its real part on the edge y = yⱼ,
/// and `im(i)` must return an enclosure of its imaginary part on the edge x = xᵢ.
fn ln_gamma_from_edges(re: impl Fn(usize) -> Interval, im: impl Fn(usize) -> Interval) -> Complex {
    // Let z = x + i y. Im(ψ(z)) = ∑ₖ y / |z + k|² ≥ 0 (DLMF 5.7.6), so Re(log Γ(z)) is decreasing
    // in y, and Im(log Γ(z)) is increasing in x.
    Complex::new(
        interval!(re(1).inf(), re(0).sup()).unwrap(),
        interval!(im(0).inf(), im(1).sup()).unwrap(),
    )
}

/// Does the same as [`ln_gamma`] for x ≤ 1/2.
fn ln_gamma_left(x: Interval, y: Interval) -> Complex {
    // log Γ(z) = s(z) - conj(g), where s(z) = -log(sin(π z) / π), g = log Γ(c), and
    // c = 1 - conj(z) (DLMF 5.5.3). For z = x + i y, ∂Re(g)/∂x = -Re(ψ(c)) and
    // ∂Im(g)/∂y = Re(ψ(c)).
    let g_psi_c = corners(x, y, |x, y| {
        ln_gamma_and_digamma(Complex::new(I_ONE - x, y))
    });
    let psi_c = interval!(g_psi_c[1][0][1].re.inf(), g_psi_c[0][1][1].re.sup()).unwrap();
    let psi = psi_c - pi_cot(x, y).re;
    let g = |i: usize, j: usize| g_psi_c[i][j][0];
    let s = corners(x, y, ln_pi_csc);
    let w = |i: usize, j: usize| s[i][j] - g(i, j).conj();
    let (_, [sin, _]) = sin_cos_pi(x);
    let ys = endpoints(y);
    // Re(ψ(z)) is the derivative of the parts of log Γ(z) along the edges. If it changes its sign,
    // especially near the poles, `between` is loose, so the bounds of s and g are also used.
    // Im(s(z)) is monotonic on the vertical edges.
    ln_gamma_from_edges(
        |j| {
            let w = between(w(0, j).re, w(1, j).re, psi, x.wid());
            let g = ln_gamma_on_edge(g_psi_c[1][j], g_psi_c[0][j], x.wid(), ComplexPart::Re);
            w.intersection(re_ln_pi_csc(sin.abs(), ys[j]) - g)
        },
        |i| {
            let w = between(w(i, 0).im, w(i, 1).im, psi, y.wid());
            let g = ln_gamma_on_edge(g_psi_c[i][0], g_psi_c[i][1], y.wid(), ComplexPart::Im);
            w.intersection(s[i][0].im.convex_hull(s[i][1].im) + g)
        },
    )
}

/// Returns an enclosure of Re(log Γ) over a horizontal edge or Im(log Γ) over a vertical edge,
/// depending on `part`, where x ≥ 1/2 and y ≥ 0. `w0` and `w1` must be enclosures of log Γ and ψ
/// at the ends of the edge, and `len` must be an upper bound of its length. x and y at the end
/// for `w1` must not be less than those at the end for `w0`.
fn ln_gamma_on_edge(w0: [Complex; 2], w1: [Complex; 2], len: f64, part: ComplexPart) -> Interval {
    // The derivative of `part` along the edge is Re(ψ), which is increasing; see `digamma_right`.
    let [f0, f1] = [w0, w1].map(|[g, psi]| [g.part(part), psi.re]);
    convex(f0, f1, len)
}

/// Returns an enclosure of log|Γ(z + k) w⁻ᶻ| + l π |Im(z)| for k, l ∈ {0, 1}, where
/// `ln_w_over_i` is an enclosure of log(w) - i π/2. It is narrow even if the terms nearly cancel.
pub(super) fn ln_gamma_over_power(k: f64, l: f64, z: Complex, ln_w_over_i: Complex) -> Interval {
    // log|w⁻ᶻ| = -Re(z) log|w| + Im(z) arg(w). Hence, for ±Im(z) ≥ 0, the result is
    //   log|Γ(z + k)| + π |Im(z)| / 2 - Re(z) log|w| + (±arg(w) - π/2 + l π) |Im(z)|.
    let [a, b] = [-ln_w_over_i.re, ln_w_over_i.im];
    let [y0, y1] = split_interval(z.im, 0.0);
    let lower = || ln_gamma_plus_linear(k, z.re, -y0, a, -b + i(l - 1.0) * Interval::PI);
    let upper = || ln_gamma_plus_linear(k, z.re, y1, a, b + i(l) * Interval::PI);
    match (y0.is_empty(), y1.is_empty()) {
        (true, _) => upper(),
        (_, true) => lower(),
        _ => lower().convex_hull(upper()),
    }
}

/// Returns an enclosure of log|Γ(z + k)| + π y / 2 + a x + b y for z = x + i y, where
/// k ∈ {0, 1} and y ≥ 0.
fn ln_gamma_plus_linear(k: f64, x: Interval, y: Interval, a: Interval, b: Interval) -> Interval {
    let [left, right] = split_interval(x, 0.5 - k);
    let right = if right.is_empty() {
        right
    } else {
        ln_gamma_plus_linear_right(k, right, y, a, b)
    };
    let left = if left.is_empty() {
        left
    } else {
        // By DLMF 5.5.3, |Γ(z + k)| = 2 π e^(-π y) / (|1 - u| |Γ(-z + 1 - k)|), where
        // u = e^(2 i π z).
        let u = (Complex::new(left, y) * (Complex::I * Interval::TAU)).exp();
        ln(Interval::TAU / (Complex::ONE - u).abs())
            - ln_gamma_plus_linear_right(1.0 - k, -left, y, a, -b)
    };
    if x == i(0.5 - k) {
        left.intersection(right)
    } else {
        left.convex_hull(right)
    }
}

/// Does the same as [`ln_gamma_plus_linear`] for x + k ≥ 1/2.
fn ln_gamma_plus_linear_right(
    k: f64,
    x: Interval,
    y: Interval,
    a: Interval,
    b: Interval,
) -> Interval {
    // Let f be the function. ∂²f/∂x² = -∂²f/∂y² = Re(ψ'(z + k)) ≥ 0 (see `digamma_right`), so
    // f is convex in x and concave in y. ∂f/∂y = π/2 - Im(ψ(z + k)) + b decreases to b as
    // y → ∞.
    let f = corners(x, y, |x, y| {
        if x.sup() == f64::INFINITY || y.sup() == f64::INFINITY {
            return [Interval::ENTIRE, MAX_TO_INF, b];
        }
        let [g, psi] = ln_gamma_and_digamma(Complex::new(x + i(k), y));
        [
            g.re + Interval::FRAC_PI_2 * y + a * x + b * y,
            psi.re + a,
            Interval::FRAC_PI_2 - psi.im + b,
        ]
    });
    let inf_on_horizontal_edge = |j: usize| {
        let [f0, f1] = [0, 1].map(|i| [f[i][j][0], f[i][j][1]]);
        convex(f0, f1, x.wid()).inf()
    };
    let sup_on_vertical_edge = |i: usize| {
        let [f0, f1] = [0, 1].map(|j| [-f[i][j][0], -f[i][j][2]]);
        -convex(f0, f1, y.wid()).inf()
    };
    let mut inf = inf_on_horizontal_edge(0);
    if b.inf() < 0.0 {
        inf = inf.min(inf_on_horizontal_edge(1));
    }
    let sup = sup_on_vertical_edge(0).max(sup_on_vertical_edge(1));
    interval!(inf, sup).unwrap()
}

/// Does the same as [`ln_gamma`] for x ≥ 1/2.
fn ln_gamma_right(x: Interval, y: Interval) -> Complex {
    let g = corners(x, y, |x, y| ln_gamma_and_digamma(Complex::new(x, y)));
    ln_gamma_from_edges(
        |j| ln_gamma_on_edge(g[0][j], g[1][j], x.wid(), ComplexPart::Re),
        |i| ln_gamma_on_edge(g[i][0], g[i][1], y.wid(), ComplexPart::Im),
    )
}

/// Returns an enclosure of the limit of s(`x` + i t) as t → `y`⁺, where s is the branch of
/// -log(sin(π z) / π) that is analytic for Im(z) > 0 and real for z ∈ (0, 1), and y ≥ 0.
fn ln_pi_csc(x: Interval, y: Interval) -> Complex {
    // Let ζ = x - n + i y, where n is the integer closest to x. s(n + ζ) = s(ζ) + i π n, and
    // sin(π ζ) = cosh(π y) (sin(π (x - n)) + i cos(π (x - n)) tanh(π y)) (DLMF 4.21.37).
    let (n, [sin, cos]) = sin_cos_pi(x);
    let arg = atan2(cos.max(I_ZERO) * tanh(Interval::PI * y), sin);
    // At the poles, the limit along the vertical line is used.
    let arg = if arg.is_empty() {
        Interval::FRAC_PI_2
    } else {
        arg
    };
    Complex::new(re_ln_pi_csc(sin.abs(), y), Interval::PI * i(n) - arg)
}

/// Returns an enclosure of π cot(π (`x` + i `y`)), where y ≥ 0.
fn pi_cot(x: Interval, y: Interval) -> Complex {
    // cot(π (x + i y)) = (p q - i s √(1 + s²)) / (p² + s²),
    // where s = sinh(π y), p = sin(π x), and q = cos(π x).
    let (_, [p, q]) = sin_cos_pi(x);
    let s = sinh(Interval::PI * y);
    let (re0, re1) = im_tanh(
        DecInterval::new(s),
        DecInterval::new(p),
        DecInterval::new(q),
    );
    let re = re1
        .map_or(re0, |re1| re0.convex_hull(re1))
        .interval()
        .unwrap();
    Complex::new(re, -re_tanh(s, p.abs())) * Interval::PI
}

/// Returns an enclosure of ψ⁽ⁿ⁾(`z`), where `z` must contain a point at which ψ⁽ⁿ⁾ is defined.
pub(super) fn polygamma(n: f64, z: Complex) -> Complex {
    thread_local! {
        static CACHE: Cache<(f64, Complex), Complex> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (n, z), || {
        if n == 0.0 {
            // ψ(conj(z)) = conj(ψ(z)).
            let upper_half = |z: Complex| {
                if z.im.sup() > 0.0 || z.im == I_ZERO {
                    digamma(z.re, z.im.intersection(POSITIVE))
                } else {
                    Complex::EMPTY
                }
            };
            upper_half(z).convex_hull(upper_half(z.conj()).conj())
        } else {
            polygamma_by_expansion(n, z)
        }
    })
}

/// Does the same as [`fn@polygamma`] for n ≥ 1.
fn polygamma_by_expansion(n: f64, z: Complex) -> Complex {
    // ψ⁽ⁿ⁾(z) = (-1)ᵖ Γ(p) S(p, z), where p = n + 1 and S(p, z) = ∑ₖ (z + k)⁻ᵖ for k = 0, 1, …
    // (DLMF 25.11.12, 25.11.1). Let -m be the pole closest to z, and let ζ = z + m. Then
    // S(p, z) = P(ζ) - (-1)ᵖ S(p, 1 - z), where P(ζ) = ∑ₖ (ζ + k)⁻ᵖ for k ∈ ℤ, and
    // P(ζ) = ζ⁻ᵖ + S(p, 1 + ζ) + (-1)ᵖ S(p, 1 - ζ). If m = 0, S(p, z) = ζ⁻ᵖ + S(p, 1 + ζ).
    let p = n + 1.0;
    let is_even = p % 2.0 == 0.0;
    let one = Complex::ONE;
    let z0 = z.mid();
    let m = (-z0.re.mid().round()).max(0.0);
    let [zeta, zeta0] = [z, z0].map(|z| z + one * i(m));

    // Below, S and P are multiplied by cᵖ to avoid overflow and underflow.
    let zeta_abs = zeta.abs();
    let c = if zeta_abs.inf() > 0.0 {
        zeta_abs.inf()
    } else {
        zeta_abs.sup()
    };
    if c == f64::INFINITY {
        return Complex::ENTIRE;
    }
    let ln_gamma_p = ln_gamma_and_digamma(one * i(p))[0].re;
    let scale = exp(ln_gamma_p - i(p) * ln(i(c)));
    let scale = if is_even { scale } else { -scale };
    // |P(ζ)| = |(2π)ᵖ / Γ(p) ∑ₖ kᵖ⁻¹ exp(±2πi k ζ)| for k = 1, 2, … and ±Im(ζ) > 0
    // (Lipschitz's formula). If y = 2π |Im(ζ)| > p, the ratios of the absolute values of
    // successive terms are at most 2ᵖ⁻¹ e⁻ʸ < 1/2, so |P(ζ)| ≤ b = 2 (2π)ᵖ / Γ(p) e⁻ʸ.
    // Likewise, |P''(ζ)| ≤ (2π)² b if y > p + 2.
    let y = Interval::TAU * z.im.abs();
    let periodic_bound = (m > 0.0 && y.inf() > p)
        .then(|| exp(Interval::LN_2 + i(p) * ln(Interval::TAU * i(c)) - ln_gamma_p - y));
    let mut bound = hurwitz_zeta_bound(p, z, c);
    if let Some(b) = periodic_bound {
        bound = bound.min(b + hurwitz_zeta_bound(p, one - z, c));
    }
    let mut w = Complex::square(bound);
    if !(z.re.is_common_interval() && z.im.is_common_interval()) {
        return w * scale;
    }

    // Each of the functions is enclosed by s₀ - s₁ (z - z₀) + e for [s₀, s₁, e]. For S(p, z),
    // s₁ = p S(p + 1, z₀), and |e| ≤ p (p + 1) / 2 |z - z₀|² max |S(p + 2, z)| (Taylor's theorem).
    let dz = z - z0;
    let e_scale = I_ONE_HALF * i(p) * i(p + 1.0) * (dz.abs() / i(c)).sqr();
    let zero = Disk::from(0.0);
    let expand = |z: Complex, z0: Complex| {
        let [s0, s1] = hurwitz_zeta(p, z0.into(), c);
        let e = e_scale * hurwitz_zeta_bound(p + 2.0, z, c);
        [s0, s1 * p / c, Disk::disk(e)]
    };
    // Returns the expansion of ±(-1)ᵖ S(p, 1 - z).
    let expand_reflected = |z: Complex, z0: Complex, is_positive: bool| {
        let [s0, s1, e] = expand(one - z, one - z0);
        if is_positive == is_even {
            [s0, -s1, e]
        } else {
            [-s0, s1, e]
        }
    };
    let add = |[s0, s1, e]: [Disk; 3], [t0, t1, f]: [Disk; 3]| [s0 + t0, s1 + t1, e + f];
    let range = |[s0, s1, e]: [Disk; 3]| Complex::from(s0 + e) - Complex::from(s1) * dz;

    let [mut rest, mut reflected] = [[zero; 3]; 2];
    let mut e_periodic = f64::INFINITY;
    if m > 0.0 {
        reflected = expand_reflected(z, z0, false);
        if let Some(b) = periodic_bound {
            w = w.intersection(range(add(reflected, [zero, zero, Disk::disk(b)])));
            if b.sup() <= 1e-16 * reflected[0].mag() {
                return w * scale;
            }
            if y.inf() > p + 2.0 {
                e_periodic = (b * I_ONE_HALF * (Interval::TAU * dz.abs()).sqr()).sup();
            }
        }
        rest = expand_reflected(zeta, zeta0, true);
    }
    rest = add(rest, expand(one + zeta, one + zeta0));

    // The range of ζ⁻ᵖ is tight near the pole, and its expansion is tight elsewhere.
    let pole_term = power(zeta.recip_hull() * i(c), p, Complex::sqr);
    w = w.intersection(pole_term + range(add(rest, reflected)));
    if let Some(recip) = Disk::from(zeta0).recip() {
        let t = recip * c;
        let t0 = power(t, p, Disk::sqr);
        let e = e_scale * power(i(c) * recip_min(zeta_abs), p + 2.0, Interval::sqr);
        let [s0, s1, e] = add(rest, [t0, t0 * t * p / c, Disk::disk(e)]);
        let e = Disk::new(0.0, 0.0, e.rad().min(e_periodic));
        w = w.intersection(range(add([s0, s1, e], reflected)));
    }
    w * scale
}

/// Returns x^`n` for a positive integer `n`.
fn power<T: Copy + Mul<Output = T>>(mut x: T, n: f64, sqr: fn(T) -> T) -> T {
    let mut n = n as u64;
    while n % 2 == 0 {
        x = sqr(x);
        n /= 2;
    }
    let mut y = x;
    while n > 1 {
        x = sqr(x);
        n /= 2;
        if n % 2 == 1 {
            y = y * x;
        }
    }
    y
}

/// Returns an enclosure of log(|π / sin(π (x + i `y`))|), where y ≥ 0 and |sin(π x)| is
/// in `abs_sin`.
fn re_ln_pi_csc(abs_sin: Interval, y: Interval) -> Interval {
    // |sin(π (x + i y))|² = sin²(π x) + sinh²(π y) (DLMF 4.21.41), which can overflow.
    // It is cosh²(π y) (t² + sin²(π x) / cosh²(π y)), where t = tanh(π y)
    // and cosh(π y) = exp(π y) / (1 + t).
    let pi_y = Interval::PI * y;
    let t = tanh(pi_y);
    let ln_abs = ln_hypot(t, abs_sin / cosh(pi_y));
    if ln_abs.is_empty() {
        MAX_TO_INF
    } else {
        LN_PI - pi_y + ln(I_ONE + t) - ln_abs
    }
}

/// Returns an integer n close to `x` and enclosures of sin(π (x - n)) and cos(π (x - n)).
fn sin_cos_pi(x: Interval) -> (f64, [Interval; 2]) {
    let n = x.mid().round();
    let t = Interval::PI * (x - i(n));
    (n, [sin(t), cos(t)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{abs, grid, im, number, re, rect, samples, set};
    use itertools::Itertools;
    use Decoration::*;

    const INF: f64 = f64::INFINITY;

    /// Evaluates the parts of log Γ if `n` is [`None`], or those of ψ⁽ⁿ⁾ otherwise.
    fn eval(n: Option<f64>, z: Complex) -> [TupperIntervalSet; 2] {
        let [x, y] = [z.re, z.im].map(set);
        [ComplexPart::Re, ComplexPart::Im].map(|part| match n {
            Some(n) => set(i(n)).polygamma_part(&x, &y, None, part),
            _ => x.ln_gamma_part(&y, None, part),
        })
    }

    fn intervals(x: &TupperIntervalSet) -> Vec<Interval> {
        x.iter().map(|x| x.x).filter(|x| !x.is_empty()).collect()
    }

    #[test]
    fn ln_gamma_over_power_bounds() {
        for (k, l, z, [r_x, r_y], w) in [
            (1.0, 0.0, [2.0, 10.0], [1.0, 2.0], [1.0, 1.0]),
            (1.0, 1.0, [2.0, -10.0], [1.0, 2.0], [-1.0, 0.5]),
            (1.0, 0.0, [2.0, 10.0], [1.0, 2.0], [-1.0, -1.0]),
            // The terms nearly cancel.
            (1.0, 0.0, [0.5, 100.0], [0.5, 20.0], [0.0, 2.0]),
            (0.0, 1.0, [2.0, -100.0], [0.5, 20.0], [0.0, 2.0]),
            // The derivative in Re(z) or Im(z) changes its sign.
            (1.0, 0.0, [5.0, 1.0], [0.5, 0.0], [6.0, 0.0]),
            (0.0, 0.0, [3.5, 3.0], [0.0, 1.0], [2.0, 2.0]),
            // The rectangles intersect both sides of Re(z + k) = 1/2 or Im(z) = 0.
            (0.0, 0.0, [0.0, 10.0], [1.0, 1.0], [0.0, 1.0]),
            (1.0, 0.0, [1.0, 0.0], [0.5, 1.0], [0.0, 1.0]),
        ] {
            let w = number(w[0], w[1]);
            let f = ln_gamma_over_power(k, l, rect(z, [r_x, r_y]), w.ln_over_i());
            let range = grid(z[0], r_x)
                .cartesian_product(grid(z[1], r_y))
                .map(|(x, y)| {
                    let power = (-number(x, y) * w.ln()).re + i(l) * Interval::PI * i(y.abs());
                    i((ln_gamma(i(x + k), i(y.abs())).re + power).mid())
                })
                .reduce(Interval::convex_hull)
                .unwrap();
            assert!(range.subset(f), "{z:?}, {w:?}: {f:?}, {range:?}");
            let ratio = f.wid() / range.wid();
            assert!(ratio < 2.0, "{z:?}, {w:?}: {ratio}");
        }

        // |Γ(1/2 + i y)|² = π / cosh(π y).
        let z = Complex::new(I_ONE_HALF, const_interval!(10.0, f64::INFINITY));
        let f = ln_gamma_over_power(0.0, 0.0, z, Complex::I.ln_over_i());
        assert!(f.subset(HALF_LN_TAU + const_interval!(-1e-12, 1e-12)));
    }

    #[test]
    fn polygamma_bounds() {
        // The bounds are compared with the ranges of samples.
        let ln_gamma = |z: Complex| ln_gamma(z.re, z.im);
        let fs: [(&dyn Fn(Complex) -> Complex, f64); 4] = [
            (&ln_gamma, 1.001),
            (&|z| polygamma(0.0, z), 1.1),
            (&|z| polygamma(1.0, z), 1.3),
            (&|z| polygamma(4.0, z), 1.3),
        ];
        for (f, max_ratio) in fs {
            for (z, r, max_ratio) in [
                ([2.5, 1.5], 0.02, max_ratio),
                ([0.25, 0.5], 0.02, max_ratio),
                ([-3.25, 2.0], 0.02, max_ratio),
                ([40.0, 30.0], 0.05, max_ratio),
                // The rectangle intersects both sides of Re(z) = 1/2.
                ([0.5, 1.25], 0.02, max_ratio),
                // Re(ψ(z)) changes its sign.
                ([1.25, 0.5], 0.05, 1.3),
                ([5.0, 1.5], 0.25, 2.0),
            ] {
                let w = f(rect(z, [r; 2]));
                let range = samples(z, r)
                    .into_iter()
                    .fold(Complex::EMPTY, |range, z| range.convex_hull(f(z).mid()));
                for (w, range) in [(w.re, range.re), (w.im, range.im)] {
                    assert!(range.subset(w), "{z:?}, {w:?}, {range:?}");
                    assert!(w.wid() < max_ratio * range.wid(), "{z:?}, {w:?}, {range:?}");
                }
            }
        }
    }

    #[test]
    fn polygamma_extreme_arguments() {
        let xs = [
            i(0.0),
            i(5e-324),
            i(-1e-140),
            i(-2.0),
            i(171.5),
            i(1e16),
            i(-1e160),
            i(f64::MAX),
            const_interval!(-1e-20, 1e-300),
            const_interval!(-3.0, 1e8),
            const_interval!(f64::MAX, INF),
            const_interval!(-INF, f64::MIN),
            Interval::ENTIRE,
        ];
        for (x, y) in xs.into_iter().cartesian_product(xs) {
            let z = Complex::new(x, y);
            let is_pole = y == I_ZERO && x.is_singleton() && !is_pole_free(x);
            for n in [None, Some(0.0), Some(1.0), Some(50.0), Some(4294967295.0)] {
                for w in eval(n, z) {
                    assert_eq!(intervals(&w).is_empty(), is_pole, "{n:?}, {z:?}");
                }
                if let Some(n) = n {
                    let w = abs!(polygamma(set(i(n)), &set(x), &set(y), None));
                    assert_eq!(intervals(&w).is_empty(), is_pole, "{n:?}, {z:?}");
                }
            }
        }
    }

    #[test]
    fn ln_gamma_branch_cut() {
        let test = |x: Interval, y: Interval, expected: &[(i32, i32)], dec: Decoration| {
            let [re, im] = eval(None, Complex::new(x, y));
            assert_eq!(im.decoration(), dec, "{x:?}, {y:?}");
            assert_eq!(re.decoration(), if dec == Trv { Trv } else { Com });
            let im = intervals(&im);
            assert_eq!(im.len(), expected.len(), "{im:?}");
            for (im, &(a, b)) in im.iter().zip(expected) {
                let expected = Interval::PI * interval!(a as f64, b as f64).unwrap();
                assert!(expected.interior(*im + const_interval!(-1e-15, 1e-15)));
                assert!(im.subset(expected + const_interval!(-0.01, 0.01)), "{im:?}");
            }
        };
        let tiny = const_interval!(-1e-9, 1e-9);
        let nonnegative = const_interval!(0.0, 1e-9);
        let x = const_interval!(-2.75, -2.25);
        test(x, I_ZERO, &[(-3, -3)], Dac);
        test(x, nonnegative, &[(-3, -3)], Dac);
        test(x, -nonnegative, &[(3, 3), (-3, -3)], Def);
        test(x, tiny, &[(3, 3), (-3, -3)], Def);
        test(x, const_interval!(-1e-9, -1e-10), &[(3, 3)], Com);
        test(const_interval!(0.25, 0.75), tiny, &[(0, 0)], Com);
        test(i(-2.0), I_ZERO, &[], Trv);
        // The value for x > p is on branch 0 and that for x < p is on branch 1, where p is a pole.
        test(
            const_interval!(-2.25, -1.75),
            I_ZERO,
            &[(-2, -2), (-3, -3)],
            Trv,
        );
        test(const_interval!(-2.0, -1.75), I_ZERO, &[(-2, -2)], Trv);
        test(const_interval!(-2.25, -2.0), I_ZERO, &[(-3, -3)], Trv);
        test(
            const_interval!(-0.25, 0.25),
            I_ZERO,
            &[(0, 0), (-1, -1)],
            Trv,
        );
        // Splitting x at -1 would be incompatible with splitting it at 0.
        test(const_interval!(-1.25, 0.0), I_ZERO, &[(-2, -1)], Trv);
        test(const_interval!(-3.25, 0.25), I_ZERO, &[(-4, 0)], Trv);

        // b - 1 is not representable for the upper bound b of x.
        let x = const_interval!(-9007199254740998.0, -9007199254740994.0);
        let im = intervals(&im!(ln_gamma(set(x), &set(I_ZERO), None)));
        assert!(im[0].sup() >= -28296951008113768.0);
    }

    #[test]
    fn polygamma_poles() {
        let around = |x: f64| interval!(x - 0.001, x + 0.001).unwrap();
        for n in [None, Some(0.0), Some(1.0), Some(2.0)] {
            for w in eval(n, number(-1.0, 0.0)) {
                assert!(intervals(&w).is_empty() && w.decoration() == Trv);
            }
            for w in eval(n, Complex::new(around(-1.0), around(0.0))) {
                assert!(!intervals(&w).is_empty() && w.decoration() == Trv);
            }
            for w in eval(n, Complex::new(around(-1.0), around(0.5))) {
                assert_eq!(w.decoration(), Com);
            }
        }
        for n in [0.0, 1.0, 2.0, 7.0] {
            for (x, y) in [
                (around(-1.0), around(0.0)),
                // The pole is a corner of the rectangle.
                (const_interval!(0.0, 0.001), const_interval!(0.0, 0.001)),
            ] {
                let w = abs!(polygamma(set(i(n)), &set(x), &set(y), None));
                let abs = intervals(&w);
                assert!(abs.iter().all(|w| w.inf() > 700.0), "{abs:?}");
            }
        }
        // On the vertical line through a pole, one of the parts of ψ⁽ⁿ⁾ has a finite limit.
        let z = Complex::new(i(-1.0), around(0.0));
        for (n, i, limit) in [
            (0.0, 0, 0.42278433509846714),
            (1.0, 1, 0.0),
            (2.0, 0, -0.4041138063191886),
        ] {
            let w = eval(Some(n), z);
            let finite = intervals(&w[i]);
            assert!(
                finite.iter().all(|w| w.contains(limit) && w.wid() < 0.1),
                "{finite:?}"
            );
            let infinite = intervals(&w[1 - i]);
            assert!(infinite.iter().all(|w| w.mig() > 900.0), "{infinite:?}");
        }
    }

    #[test]
    fn polygamma_real_arguments() {
        let site = Some(Site::new(0));
        let zero = &set(I_ZERO);
        let undefined = &TupperIntervalSet::new();
        let x = set(const_interval!(1.0, 2.0));
        assert_eq!(re!(ln_gamma(x, zero, None)), x.ln_gamma());
        assert!(re!(ln_gamma(x, undefined, None)).is_empty());
        assert!(re!(polygamma(zero, &x, undefined, None)).is_empty());
        assert!(intervals(&im!(ln_gamma(x, zero, site)))
            .iter()
            .all(|v| *v == I_ZERO));
        for n in [0.0, 1.0, 2.0] {
            let n = set(i(n));
            for x in [const_interval!(-1.25, -0.75), const_interval!(1.0, 2.0)].map(set) {
                assert_eq!(
                    abs!(polygamma(n, &x, zero, None)),
                    n.polygamma(&x, None).abs()
                );
                let re = n.polygamma(&x, site);
                assert_eq!(re!(polygamma(n, &x, zero, site)), re);
                assert_eq!(im!(polygamma(n, &x, zero, site)), zero * &re);
            }
        }
    }

    #[test]
    fn polygamma_unbounded() {
        let above = |x: f64| interval!(x, INF).unwrap();
        let below = |x: f64| interval!(-INF, x).unwrap();
        let unit = const_interval!(0.0, 1.0);
        let upper = const_interval!(1.0, 10.0);

        // log Γ(1) = log Γ(2) = 0.
        assert!(ln_gamma(const_interval!(1.0, 2.0), above(0.0)).re.sup() < 1e-10);
        assert!(ln_gamma(above(100.0), unit).re.inf() > 350.0);
        assert!(ln_gamma(above(100.0), above(1.0)).im.inf() > 4.0);
        assert!(ln_gamma(const_interval!(-2.0, 2.0), above(100.0)).re.sup() < -100.0);
        assert!(ln_gamma(below(-100.0), unit).im.sup() < -300.0);
        assert!(ln_gamma(below(-100.0), upper).re.sup() < -300.0);

        let half_pi = Interval::FRAC_PI_2.sup();
        for x in [above(100.0), below(-100.0)] {
            let w = polygamma(0.0, Complex::new(x, upper));
            assert!(
                w.re.inf() > 4.5 && w.im.subset(const_interval!(0.0, 3.2)),
                "{w:?}"
            );
        }
        let w = polygamma(0.0, Complex::new(unit, above(100.0)));
        assert!(w.re.inf() > 4.5 && w.im.inf() > 1.5 && w.im.sup() < half_pi + 0.1);
        for z in [
            Complex::new(above(100.0), unit),
            Complex::new(unit, below(-100.0)),
        ] {
            let w = polygamma(1.0, z);
            assert!(w.re.mag().max(w.im.mag()) < 0.02, "{w:?}");
        }
        // |ψ⁽¹⁾(x + i y)| tends to 4π² e^(-2π |y|) (1 + O(e^(-2π |y|))) as x → -∞.
        for y in [upper, -upper] {
            let abs = abs_polygamma(1.0, Complex::new(below(-100.0), y));
            assert!(abs.sup() < 0.3, "{abs:?}");
        }
    }

    #[test]
    fn polygamma_values() {
        // log Γ(z), ψ(z), ψ⁽¹⁾(z), and ψ⁽⁷⁾(z).
        for (z, expected) in [
            (
                (2.5, 1.5),
                [
                    (-0.2271122407932273, 1.171292934664603),
                    (0.9183024534081572, 0.6372094889077113),
                    (0.3215926875589478, -0.23501718969031632),
                    (-0.4988915028437242, 0.8881013434119929),
                ],
            ),
            (
                (-3.25, -2.0),
                [
                    (-6.051631383568649, 9.04521553091202),
                    (1.4482338664275052, -2.6535304879776076),
                    (-0.2074877406539693, 0.10952255521472494),
                    (0.022425580567137355, 8.46594065173376),
                ],
            ),
            (
                (40.0, 30.0),
                [
                    (96.14014732497094, 112.7779839809793),
                    (3.904013670970737, 0.6495331080763171),
                    (0.016055530773019827, -0.012193248008059787),
                    (-1.6146834176779396e-10, 9.610583621345639e-10),
                ],
            ),
        ] {
            for (n, (re, im)) in [None, Some(0.0), Some(1.0), Some(7.0)]
                .into_iter()
                .zip(expected)
            {
                let tol = 1e-11 * f64::hypot(re, im);
                for (w, expected) in eval(n, number(z.0, z.1)).iter().zip([re, im]) {
                    let w = intervals(w)[0] - i(expected);
                    assert!(
                        w.contains(0.0) || w.mig() < 1e-4 * tol,
                        "{n:?}, {z:?}, {w:?}"
                    );
                    assert!(w.mag() < tol, "{n:?}, {z:?}, {w:?}");
                }
            }
        }
    }
}
