//! The gamma function Γ(z) and the beta function B(a, b) for complex z, a, and b.
//!
//! They are evaluated with an expansion of Γ about the centers of the rectangles;
//! see [`Expansion`].

use super::{
    arithmetic::{recip_min, Complex, Disk},
    polygamma::{hurwitz_zeta_bound, polygamma},
    *,
};
use crate::arb_interval_set_ops::{
    beta_over, cached, cos, cosh, exp, is_pole_free, rgamma_over, sin, sinh, split_at_gamma_pole,
    tanh, Cache,
};
use std::cell::RefCell;

impl TupperIntervalSet {
    /// Evaluates |B(x + i y, a + i b)|, where x is `self`.
    pub fn abs_beta(&self, y: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.beta_part(y, a, b, site, |(_, abs)| abs)
    }

    /// Evaluates |Γ(x + i y)|, where x is `self`.
    pub fn abs_gamma(&self, y: &Self) -> Self {
        self.gamma_part(y, |x| x.gamma(None), gamma, |(_, abs)| abs)
    }

    /// Evaluates Im(B(x + i y, a + i b)), where x is `self`.
    pub fn im_beta(&self, y: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.beta_part(y, a, b, site, |(w, _)| w.im)
    }

    /// Evaluates Im(Γ(x + i y)), where x is `self`.
    pub fn im_gamma(&self, y: &Self) -> Self {
        self.gamma_part(y, |x| x.gamma(None), gamma, |(w, _)| w.im)
    }

    /// Evaluates Im(1/Γ(x + i y)), where x is `self`.
    pub fn im_recip_gamma(&self, y: &Self) -> Self {
        let real = |x: &Self| x.gamma(None).recip(None);
        self.gamma_part(y, real, recip_gamma, |(w, _)| w.im)
    }

    /// Evaluates Re(B(x + i y, a + i b)), where x is `self`.
    pub fn re_beta(&self, y: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.beta_part(y, a, b, site, |(w, _)| w.re)
    }

    /// Evaluates Re(Γ(x + i y)), where x is `self`.
    pub fn re_gamma(&self, y: &Self, site: Option<Site>) -> Self {
        self.gamma_part(y, |x| x.gamma(site), gamma, |(w, _)| w.re)
    }

    /// Evaluates Re(1/Γ(x + i y)), where x is `self`.
    pub fn re_recip_gamma(&self, y: &Self) -> Self {
        let real = |x: &Self| x.gamma(None).recip(None);
        self.gamma_part(y, real, recip_gamma, |(w, _)| w.re)
    }

    /// Evaluates `part`(B(x + i y, a + i b)), where x is `self`.
    fn beta_part(
        &self,
        y: &Self,
        a: &Self,
        b: &Self,
        site: Option<Site>,
        part: fn((Complex, Interval)) -> Interval,
    ) -> Self {
        Self::gamma_part_if_real(|| self.beta(a, site), &[y, b], part).unwrap_or_else(|| {
            Self::map_n([self, y, a, b], None, |[x, y, a, b]| {
                let args = [Complex::new(x, y), Complex::new(a, b)];
                outside_poles(args, |args| part(beta(args)))
            })
        })
    }

    /// Evaluates `part`(f(x + i y)), where x is `self`, f is Γ or 1/Γ, and `real` evaluates f(x).
    fn gamma_part(
        &self,
        y: &Self,
        real: impl FnOnce(&Self) -> Self,
        f: fn(Complex) -> (Complex, Interval),
        part: fn((Complex, Interval)) -> Interval,
    ) -> Self {
        Self::gamma_part_if_real(|| real(self), &[y], part).unwrap_or_else(|| {
            Self::map_n([self, y], None, |[x, y]| {
                outside_poles([Complex::new(x, y)], |[z]| part(f(z)))
            })
        })
    }

    /// Evaluates `part`(`real`()), or returns [`None`] if one of `ims`, the imaginary parts
    /// of the arguments, is not 0.
    fn gamma_part_if_real(
        real: impl FnOnce() -> Self,
        ims: &[&Self],
        part: fn((Complex, Interval)) -> Interval,
    ) -> Option<Self> {
        let [u, v] = Self::parts_if_real(real, ims)?;
        Some(u.map2_continuous(&v, |u, v| part((Complex::new(u, v), u.abs()))))
    }
}

/// An expansion of Γ about a point z₀ in a rectangle. For each point z in the rectangle,
/// Γ(z) = f exp(l + s (z - z₀)) / h for some numbers f, l, s, and h in the enclosures,
/// where f and s are the same for all z.
///
/// h is 1 unless the rectangle is wide relative to the distance from z₀ to the nearest pole of Γ.
pub(super) struct Expansion {
    pub(super) f: Disk,
    recip_f: Disk,
    pub(super) l: Disk,
    pub(super) s: Disk,
    h: Complex,
}

impl Expansion {
    const ENTIRE: Self = Self {
        f: Disk::ENTIRE,
        recip_f: Disk::ENTIRE,
        l: Disk::ENTIRE,
        s: Disk::ENTIRE,
        h: Complex::ONE,
    };

    /// Expands Γ over `z` about `z0`.
    ///
    /// If `omit_h` is `true` and Re(`z0`) < 1/2, it expands (1 - e^(±2πi z)) Γ(z) instead,
    /// where the sign is + if Im(`z0`) ≥ 0 and - otherwise.
    fn new(z: Complex, z0: Complex, omit_h: bool) -> Self {
        if z0.im.mid() < 0.0 {
            // Γ(conj(z)) = conj(Γ(z)).
            let g = Self::new_upper_half(z.conj(), z0.conj(), omit_h);
            Self {
                f: g.f.conj(),
                recip_f: g.recip_f.conj(),
                l: g.l.conj(),
                s: g.s.conj(),
                h: g.h.conj(),
            }
        } else {
            Self::new_upper_half(z, z0, omit_h)
        }
    }

    /// Does the same as [`Expansion::new`] for Im(`z0`) ≥ 0.
    fn new_upper_half(z: Complex, z0: Complex, omit_h: bool) -> Self {
        // By Taylor's theorem, the error of the linear approximation of log Γ about z₀ is at most
        // r²/2 max |ψ'|, where r = |z - z₀|.
        let half_r2 = (z - z0).abs().sqr() * I_ONE_HALF;
        if z0.re.mid() >= 0.5 {
            let g = Self::stirling(z0.into());
            return Self {
                l: g.l + Disk::error(half_r2 * trigamma_bound(z)),
                ..g
            };
        }

        // Γ(z) = π (-1)ⁿ / (sin(π ζ) Γ(1 - z)), where n is an integer and ζ = z - n (DLMF 5.5.3).
        // Three forms of 1 / sin(π ζ) are used below.
        let one = Complex::ONE;
        let pi_i = Complex::I * Interval::PI;
        let n = z0.re.mid().round();
        let [zeta, zeta0] = [z, z0].map(|z| Complex::new(z.re - point(n), z.im));
        let g = Self::stirling((one - z0).into());
        // Returns the expansion for π / sin(π ζ) = exp(l + s (ζ - ζ₀) + δ) / h, where |δ| ≤ `e`.
        let expansion = |l: Complex, s: Complex, e: Interval, h: Complex| {
            let odd = if n % 2.0 == 0.0 { I_ZERO } else { I_ONE };
            Self {
                f: g.recip_f,
                recip_f: g.f,
                l: Disk::from(l + pi_i * odd) - g.l
                    + Disk::error(half_r2 * trigamma_bound(one - z) + e),
                s: Disk::from(s) + g.s,
                h,
            }
        };

        // π / sin(π ζ) = 2π exp(πi (ζ - 1/2)) / h(ζ), where h(ζ) = 1 - e^(2πi ζ).
        let l = Complex::new(I_TWO * HALF_LN_TAU, -Interval::FRAC_PI_2) + pi_i * zeta0;
        if omit_h {
            return expansion(l, pi_i, I_ZERO, one);
        }
        // By Taylor's theorem, the error of the linear approximation of log h about ζ₀ is at most
        // r²/2 max |(log h)''|, where r = |ζ - ζ₀| and |(log h)''| = |π / sin(π ζ)|².
        let e = half_r2 * pi_csc_sqr_bound(zeta);
        if e.sup() <= 0.25 {
            let h0 = Disk::from(one_minus_exp(zeta0));
            if let Some(recip_h0) = h0.recip() {
                // (-log h)' = 2πi (1/h - 1).
                let g = expansion(l, pi_i, e, one);
                return Self {
                    f: g.f * recip_h0,
                    recip_f: g.recip_f * h0,
                    s: g.s + (recip_h0 - Disk::from(one)) * Disk::from(pi_i * I_TWO),
                    ..g
                };
            }
        }
        let zeta_abs = zeta.abs();
        if zeta_abs.sup() <= 0.75 {
            // π / sin(π ζ) = exp(π² ζ²/6 + ε) / ζ (DLMF 4.22.1),
            // where |ε| ≤ 0.9 |ζ|⁴ for |ζ| ≤ 3/4.
            let c = Interval::PI.sqr() / point(6.0);
            let e = c * (I_TWO * half_r2) + const_interval!(0.9, 0.9) * zeta_abs.sqr().sqr();
            return expansion(zeta0.sqr() * c, zeta0 * (I_TWO * c), e, zeta);
        }
        expansion(l, pi_i, I_ZERO, one_minus_exp(zeta))
    }

    /// Expands Γ over {z} about z for a number z in the disk `z`, where Re(z) ≥ 1/2.
    pub(super) fn stirling(z: Disk) -> Self {
        // B₂ₖ / (2k (2k - 1)) for k = 1, …, 9.
        const C: [f64; 9] = [
            1.0 / 12.0,
            -1.0 / 360.0,
            1.0 / 1260.0,
            -1.0 / 1680.0,
            1.0 / 1188.0,
            -691.0 / 360360.0,
            1.0 / 156.0,
            -3617.0 / 122400.0,
            43867.0 / 244188.0,
        ];

        // Γ(z) = Γ(w) / p and ψ(z) = ψ(w) - p'/p, where w = z + n, p = z (z + 1) ⋯ (z + n - 1),
        // and p' is the derivative of p with respect to z (DLMF 5.5.1, 5.5.2).
        let one = Disk::from(1.0);
        let [mut w, mut p, mut dp] = [z, one, Disk::from(0.0)];
        while w.mag() < 10.0 {
            dp = dp * w + p;
            p = p * w;
            w = w + one;
        }
        let (true, Some(ln), Some(recip_w), Some(recip_p)) =
            (w.mig() >= 9.9, w.ln(), w.recip(), p.recip())
        else {
            return Self::ENTIRE;
        };

        // log Γ(w) = (w - 1/2) log(w) - w + log(2π)/2 + ∑ₖ Cₖ / w^(2k-1) + e₁ and
        // ψ(w) = log(w) - 1/(2w) - ∑ₖ (2k - 1) Cₖ / w^(2k) - e₂ (DLMF 5.11.1, 5.11.2), where
        // |e₁| ≤ sec²⁰(ph(w)/2) |B₂₀| / (380 |w|¹⁹) < 1.8 × 10⁻¹⁶ and
        // |e₂| ≤ sec²¹(ph(w)/2) |B₂₀| / (20 |w|²⁰) < 4.7 × 10⁻¹⁶ (DLMF §5.11(ii)),
        // since |ph(w)| ≤ π/2 and |w| ≥ 9.9. The errors of `C` and 2k - 1 times it are
        // below 10⁻¹⁷ after the division by w or w².
        let e1 = Disk::new(0.0, 0.0, 2e-16);
        let e2 = Disk::new(0.0, 0.0, 5e-16);
        let u = recip_w.sqr();
        let [mut sum, mut psi_sum] = [Disk::from(0.0); 2];
        for (i, c) in C.iter().enumerate().rev() {
            sum = sum * u + Disk::from(*c);
            psi_sum = psi_sum * u + Disk::from(c * (2 * i + 1) as f64);
        }
        let half = Disk::from(0.5);
        let c = Disk::from(Complex::new(HALF_LN_TAU - I_ONE_HALF, I_ZERO));
        Self {
            f: recip_p,
            recip_f: p,
            l: (w - half) * (ln - one) + c + sum * recip_w + e1,
            s: ln - half * recip_w - psi_sum * u + e2 - dp * recip_p,
            h: Complex::ONE,
        }
    }
}

/// log(2π) / 2.
pub(super) const HALF_LN_TAU: Interval = const_interval!(0.9189385332046727, 0.9189385332046728);

/// Returns an enclosure of |B(`a`, `b`)|, which is [0, +∞] unless Re(`a`) > 0 and Re(`b`) > 0.
fn abs_beta_by_integral(a: Complex, b: Complex) -> Interval {
    if a.re.inf() <= 0.0 || b.re.inf() <= 0.0 {
        return POSITIVE;
    }
    // |B(a, b)| ≤ B(Re(a), Re(b)), which is decreasing in both arguments (DLMF 5.12.1).
    let sup = beta_over(point(a.re.inf()), point(b.re.inf()));
    // Let Im(a) ≥ m and Im(b) ≤ -m for m ≥ 0, exchanging a and b if necessary. On the ray
    // t = r exp(2 i θ), 0 ≤ θ < π/2, |t^(a-1)| = r^(Re(a)-1) exp(-2 θ Im(a)),
    // |1 + t| ≥ (1 + r) cos(θ), and 0 ≤ ph(1 + t) ≤ 2 θ. Therefore, rotating the path
    // of the integral B(a, b) = ∫₀^∞ t^(a-1) (1 + t)^(-a-b) dt (DLMF 5.12.3) onto the ray gives
    // |B(a, b)| ≤ B(Re(a), Re(b)) exp(-2 θ m) / cos(θ)^s, where s = Re(a + b).
    // This bound is smallest at tan(θ) = 2 m / s.
    let m = |a: Complex, b: Complex| a.im.inf().min(-b.im.sup());
    let m = m(a, b).max(m(b, a)).max(0.0);
    let s = a.re + b.re;
    let tan = point((m / (0.5 * s.sup())).min(f64::MAX));
    let decay = exp(s * ln_hypot(I_ONE, tan) - I_TWO * point(m) * atan2(tan, I_ONE));
    interval!(0.0, (sup * decay.min(I_ONE)).sup()).unwrap()
}

/// Returns an enclosure of |Γ(`z`)|, which is tighter than that given by [`expand`]
/// if `z` is wide.
fn abs_gamma(z: Complex) -> Interval {
    thread_local! {
        static CACHE: Cache<Complex, Interval> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, z, || {
        // |Γ(x + i y)| is decreasing in |y| (DLMF 5.8.3).
        let y = z.im.abs();
        let [min, max] = [y.sup(), y.inf()].map(|y| abs_gamma_on_line(z.re, y));
        interval!(min.inf(), max.sup()).unwrap()
    })
}

/// Returns an enclosure of |Γ(`x` + i `y`)|, where `y` must be nonnegative.
fn abs_gamma_on_line(x: Interval, y: f64) -> Interval {
    if y == 0.0 {
        let abs = rgamma_over(x).abs().recip();
        // `abs` is empty if 1/Γ is 0 on `x`.
        return if abs.is_empty() { POSITIVE } else { abs };
    } else if y == f64::INFINITY {
        return POSITIVE;
    }
    let pi_y = Interval::PI * point(y);
    let cosh = cosh(pi_y);
    // Γ(x) / √cosh(π y) ≤ |Γ(x + i y)| ≤ Γ(x) for x ≥ 1/2 (DLMF 5.6.6, 5.6.7).
    let c = interval!(1.0, cosh.sqrt().sup()).unwrap();
    let right = |x: Interval| {
        let x = x.intersection(const_interval!(0.5, f64::INFINITY));
        if x.is_empty() {
            x
        } else {
            rgamma_over(x).recip() / c
        }
    };
    // |Γ(z)| = π / |sin(π z) Γ(1 - z)| (DLMF 5.5.3), and
    // sinh(π |Im(z)|) ≤ |sin(π z)| ≤ cosh(π Im(z)) (DLMF 4.18.5).
    let left = Interval::PI / (sinh(pi_y).convex_hull(cosh) * right(I_ONE - x));
    let (_, abs, _) = gamma_by_expansion(Complex::new(x, point(y)));
    abs.intersection(right(x).convex_hull(left))
}

/// Returns enclosures of B(a, b) and |B(a, b)|, where each of `args` = \[a, b\] must contain
/// a point at which Γ is defined.
fn beta(args: [Complex; 2]) -> (Complex, Interval) {
    thread_local! {
        static CACHE: Cache<[Complex; 2], (Complex, Interval)> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, args, || {
        // B(a, b) = Γ(a) Γ(b) / Γ(s), where s = a + b (DLMF 5.12.1).
        let [a, b] = args;
        let [a0, b0] = args.map(Complex::mid);
        let [s, s0] = [a + b, a0 + b0];
        // If b is a positive integer and Re(s₀) < 1/2, then 1 - e^(±2πi a) = 1 - e^(±2πi s) and
        // Re(a₀) < 1/2, so the factors in the expansions of Γ(a) and Γ(s) cancel out.
        let omit_h = s0.re.mid() < 0.5 && args.into_iter().any(is_positive_integer);
        let [ga, gb, gs] = [(a, a0), (b, b0), (s, s0)].map(|(z, z0)| Expansion::new(z, z0, omit_h));
        let (mut w, mut abs, is_loose) = expand(
            ga.f * gb.f * gs.recip_f,
            ga.l + gb.l - gs.l,
            [(ga.s - gs.s, a - a0), (gb.s - gs.s, b - b0)],
            [gs.h, ga.h * gb.h],
        );
        if is_loose {
            let [gamma_a, gamma_b] = args.map(|z| (gamma(z).0, abs_gamma(z)));
            abs = abs.intersection(gamma_a.1 * gamma_b.1 / abs_gamma(s));
            for (a, b, gamma_b) in [(a, b, gamma_b), (b, a, gamma_a)] {
                let (w1, abs1) = beta_by_quotient(a, b, gamma_b);
                w = w.intersection(w1);
                abs = abs.intersection(abs1);
            }
        }
        let w = w
            .intersection(beta_near_pole(a, b))
            .intersection(beta_near_pole(b, a));
        (w.intersection(Complex::square(abs)), abs)
    })
}

/// Returns enclosures of B(`a`, `b`) and |B(`a`, `b`)|, which are tighter than those given
/// by [`expand`] if `a` is wide and far from 0. `gamma_b` must consist of enclosures of Γ(`b`)
/// and |Γ(`b`)|.
fn beta_by_quotient(a: Complex, b: Complex, gamma_b: (Complex, Interval)) -> (Complex, Interval) {
    let (gamma_b, abs_gamma_b) = gamma_b;
    if a.im.sup() <= 0.0 && (a.im.inf() < 0.0 || b.im.sup() < 0.0) {
        // B(conj(a), conj(b)) = conj(B(a, b)).
        let (w, abs) = beta_by_quotient(a.conj(), b.conj(), (gamma_b.conj(), abs_gamma_b));
        return (w.conj(), abs);
    }
    // B(a, b) = Γ(b) exp(q(a)), where q(a) = log(Γ(a) / Γ(a + b)).
    let q_and_abs = |a: Complex| {
        let q = ln_gamma_quotient(a, b);
        let abs = abs_gamma_b * exp(q.re);
        (q, abs.intersection(abs_beta_by_integral(a, b)))
    };
    let (q, abs) = q_and_abs(a);
    // B(a, b) = B(c, b) sin(π (a + b)) / sin(π a) = B(c, b) exp(-πi b) h(a + b) / h(a), where
    // c = 1 - a - b and h(z) = 1 - e^(2πi z) (DLMF 5.5.3). For Im(a) ≥ 0, h(a) is bounded.
    let (qc, abs_c) = q_and_abs(Complex::ONE - a - b);
    let [ha, hs] = [a, a + b].map(one_minus_exp);
    let left = ha.recip().map_or(Complex::ENTIRE, |r| {
        (qc - Complex::I * Interval::PI * b).exp() * hs * r
    });
    // |h(z)| is also in |1 + [-1, 1] e^(-2π Im(z))|, which can be tighter if Re(z) is wide.
    let abs_h = |z: Complex, h: Complex| {
        let r = exp(-Interval::TAU * z.im);
        h.abs()
            .intersection((I_ONE + const_interval!(-1.0, 1.0) * r).abs())
    };
    let abs_left = exp(Interval::PI * b.im) * abs_h(a + b, hs) / abs_h(a, ha) * abs_c;
    (
        gamma_b * q.exp().intersection(left),
        abs.intersection(abs_left),
    )
}

/// Returns an enclosure of B(`a`, `b`), which is ℂ if `a` is away from the poles of Γ;
/// see [`laurent`].
fn beta_near_pole(a: Complex, b: Complex) -> Complex {
    // For large n, the product r below has too many factors.
    let Some((n, zeta)) = near_pole(a).filter(|&(n, _)| n <= 100.0) else {
        return Complex::ENTIRE;
    };
    if n == 0.0 && near_pole(b).is_some_and(|(n, _)| n == 0.0) {
        // B(a, b) = (1/a + 1/b) exp(g), where g = log(Γ(1 + a) Γ(1 + b) / Γ(1 + a + b))
        // = -a b ∫₀¹ ∫₀¹ ψ'(1 + a t + b u) dt du. Since |ψ'(w)| ≤ ψ'(Re(w)) ≤ ψ'(1/2) < 5
        // (DLMF 5.15.1), |exp(g) - 1| ≤ 1.2 |g| ≤ 6 |a b|, so |B(a, b) - 1/a - 1/b| ≤ 6 |a + b|.
        let e = point(6.0) * (a + b).abs();
        return a.recip_hull() + b.recip_hull() + Complex::square(e);
    }
    // B(ζ - n, b) = Γ(ζ - n) Γ(b) / Γ(b - n + ζ) = r exp(s ζ + e) / ζ, where
    // r = (1 - b) (2 - b) ⋯ (n - b) / n! and s = ψ(n + 1) - ψ(b - n); see `gamma_near_pole`
    // for Γ(ζ - n). log Γ(b - n + ζ) is expanded at ζ = 0.
    let w = b - Complex::ONE * point(n);
    let z = w.convex_hull(w + zeta);
    let trigamma = if z.re.inf() >= 0.0 {
        trigamma_bound(z)
    } else {
        // ψ'(z) = π² / sin²(π z) - ψ'(1 - z) (DLMF 5.15.6).
        pi_csc_sqr_bound(z) + trigamma_bound(Complex::ONE - z)
    };
    if trigamma.sup() == f64::INFINITY {
        return Complex::ENTIRE;
    }
    let r = (1..=n as u32).fold(Complex::ONE, |r, k| {
        let k = point(k.into());
        r * (Complex::ONE * k - b) * k.recip()
    });
    let s = polygamma(0.0, Complex::ONE * point(n + 1.0)) - polygamma(0.0, w);
    laurent(zeta, r, s, point(3.0) + trigamma * I_ONE_HALF)
}

/// Returns enclosures of w = f exp(l + ∑ₖ sₖ dₖ) h₁ / h₂ and |w| for `sd` = \[(s₁, d₁), …\],
/// and `true` if they can be loose since one of dₖ is wide.
fn expand<const N: usize>(
    f: Disk,
    l: Disk,
    sd: [(Disk, Complex); N],
    [h1, h2]: [Complex; 2],
) -> (Complex, Interval, bool) {
    // The exponent is l₀ + t for a number l₀ close to the center of `l`, and |t| ≤ r.
    let l0 = Complex::from(l).mid();
    let e = l - l0.into();
    let t = sd
        .iter()
        .fold(e.into(), |t: Complex, &(s, d)| t + Complex::from(s) * d);
    let r = sd.iter().fold(e.abs(), |r, (s, d)| r + s.abs() * d.abs());
    let (w, abs) = if r.sup() <= 0.5 && f.rad().is_finite() {
        // |eᵗ - 1 - t| ≤ 0.6 |t|², and |eᵗ| = eᵘ, where u = Re(t) and 1 + u ≤ eᵘ ≤ 1 + u + 0.6 u².
        let e2 = Disk::new(
            1.0,
            0.0,
            (e.abs() + const_interval!(0.6, 0.6) * r.sqr()).sup(),
        );
        // e^(Re(l₀)) can be too small or too large for a disk.
        let w0 = f * Disk::from(Complex::new(cos(l0.im), sin(l0.im)));
        let scale = exp(l0.re);
        let w = sd.iter().fold((w0 * e2).into(), |w: Complex, &(s, d)| {
            w + Complex::from(w0 * s) * d
        });
        let abs = f.abs() * (I_ONE + t.re + const_interval!(0.0, 0.6) * t.re.sqr());
        (w * scale, abs * scale)
    } else {
        let t = f.ln().map_or(Complex::ENTIRE, Complex::from) + l0 + t;
        (t.exp(), exp(t.re))
    };
    let w = h2.recip().map_or(Complex::ENTIRE, |r| w * h1 * r);
    (w, abs * h1.abs() / h2.abs(), r.sup() > 1.0)
}

/// Returns enclosures of Γ(`z`) and |Γ(`z`)|, where `z` must contain a point at which Γ is defined.
fn gamma(z: Complex) -> (Complex, Interval) {
    thread_local! {
        static CACHE: Cache<Complex, (Complex, Interval)> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, z, || {
        let (w, mut abs, is_loose) = gamma_by_expansion(z);
        if is_loose {
            abs = abs.intersection(abs_gamma(z));
        }
        let w = w.intersection(gamma_near_pole(z));
        (w.intersection(Complex::square(abs)), abs)
    })
}

/// Returns the same as [`expand`] for Γ(`z`), where `z` must contain a point at which Γ is defined.
fn gamma_by_expansion(z: Complex) -> (Complex, Interval, bool) {
    let z0 = z.mid();
    let g = Expansion::new(z, z0, false);
    expand(g.f, g.l, [(g.s, z - z0)], [Complex::ONE, g.h])
}

/// Returns an enclosure of Γ(`z`), which is ℂ away from the poles; see [`laurent`].
fn gamma_near_pole(z: Complex) -> Complex {
    near_pole(z).map_or(Complex::ENTIRE, |(n, zeta)| {
        // Γ(ζ - n) = (-1)ⁿ / n! exp(ψ(n + 1) ζ + e) / ζ (DLMF 5.5.3), where
        // |e| ≤ (π²/6 + 0.9 |ζ|² + max |ψ'(n + 1 - ζ)| / 2) |ζ|² < 3 |ζ|² (DLMF 4.22.1), since
        // |ψ'(w)| ≤ ψ'(Re(w)) ≤ ψ'(3/4) < 2.55 for w = n + 1 - ζ (DLMF 5.15.1).
        let sign = if n % 2.0 == 0.0 { 1.0 } else { -1.0 };
        let r = rgamma_over(point(n + 1.0)) * point(sign);
        let s = polygamma(0.0, Complex::ONE * point(n + 1.0));
        laurent(zeta, Complex::ONE * r, s, point(3.0))
    })
}

/// Returns `true` if `z` is {n} for a positive integer n.
fn is_positive_integer(z: Complex) -> bool {
    let x = z.re.inf();
    z.im == I_ZERO && z.re.is_singleton() && x > 0.0 && x % 1.0 == 0.0
}

/// Returns an enclosure of r exp(s ζ + e) / ζ for r, s, and ζ in `r`, `s`, and `zeta`, where
/// |e| ≤ c |ζ|² for c in `c`. It is ℂ if |ζ| is not small enough.
///
/// Unlike a product with 1/ζ, it is tight even if one of the parts is much smaller than the other.
fn laurent(zeta: Complex, r: Complex, s: Complex, c: Interval) -> Complex {
    let abs = zeta.abs();
    let q = s.abs() + c * abs;
    if (q * abs).sup() > 0.5 {
        return Complex::ENTIRE;
    }
    // |exp(s ζ + e) - 1 - s ζ| ≤ |e| + 0.6 |s ζ + e|².
    let e = abs * (c + const_interval!(0.6, 0.6) * q.sqr());
    (zeta.recip_hull() + s + Complex::square(e)) * r
}

/// Returns an enclosure of a logarithm of Γ(`a`) / Γ(`a` + `b`), which is ℂ if Re(`a`)
/// or Re(`a` + `b`) can be negative.
fn ln_gamma_quotient(a: Complex, b: Complex) -> Complex {
    // Γ(a + b) / Γ(a) = exp(b ∫₀¹ ψ(a + b t) dt).
    let z = a.convex_hull(a + b);
    if z.re.inf() < 0.0 {
        return Complex::ENTIRE;
    }
    // |ψ(z) - log(z)| ≤ 1 / (2 |z|) + sec³(ph(z)/2) / (12 |z|²) (DLMF 5.11.2, §5.11(ii)),
    // where sec³(ph(z)/2) / 12 ≤ √8 / 12 < 0.24 since |ph(z)| ≤ π/2.
    let t = recip_min(z.abs());
    let e = t * (I_ONE_HALF + const_interval!(0.24, 0.24) * t);
    -(b * (z.ln() + Complex::square(e)))
}

/// Returns n and an enclosure of `z` + n for the pole -n of Γ if |`z` + n| ≤ 1/4.
fn near_pole(z: Complex) -> Option<(f64, Complex)> {
    let n = -z.re.mid().round();
    let zeta = Complex::new(z.re + point(n), z.im);
    (n >= 0.0 && zeta.abs().sup() <= 0.25).then_some((n, zeta))
}

/// Returns an enclosure of 1 - e^(2πi `z`).
fn one_minus_exp(z: Complex) -> Complex {
    // 1 - e^(2πi (x + i y)) = 2 (s² + t c² - i (1 - t) s c) / (1 + t),
    // where s = sin(π x), c = cos(π x), and t = tanh(π y).
    let [s, c] = [sin, cos].map(|f| f(Interval::PI * z.re));
    let t = tanh(Interval::PI * z.im);
    // s² + t c² = t + (1 - t) s², which is increasing in both s² and t.
    let re = |s2: f64, t: f64| point(t) + (I_ONE - point(t)) * point(s2);
    let s2 = s.sqr();
    let re = interval!(re(s2.inf(), t.inf()).inf(), re(s2.sup(), t.sup()).sup()).unwrap();
    Complex::new(re, (t - I_ONE) * s * c) * (I_TWO / (I_ONE + t))
}

/// Returns the value and the decoration of a function of `args` that is undefined
/// where one of `args` is a pole of Γ and continuous elsewhere, in the form
/// for [`TupperIntervalSet::map_n`]. `f` must evaluate the function for rectangles
/// each of which contains a point at which Γ is defined.
pub(super) fn outside_poles<const N: usize>(
    args: [Complex; N],
    f: impl Fn([Complex; N]) -> Interval,
) -> ([Interval; 3], Decoration) {
    let contains_pole = |z: &Complex| z.im.contains(0.0) && !is_pole_free(z.re);
    let Some(i) = args.iter().position(contains_pole) else {
        return ([f(args), Interval::EMPTY, Interval::EMPTY], Decoration::Com);
    };
    let is_pole = |z: &Complex| contains_pole(z) && z.re.is_singleton() && z.im == I_ZERO;
    if args.iter().any(is_pole) {
        return ([Interval::EMPTY; 3], Decoration::Trv);
    }
    // On the vertical and horizontal lines through the pole, the parts of the function
    // can approach -∞ on one side of the pole and +∞ on the other.
    let z = args[i];
    let sides: SmallVec<[Complex; 2]> = if z.im == I_ZERO {
        split_at_gamma_pole(z.re)
            .into_iter()
            .map(|x| Complex::new(x, z.im))
            .collect()
    } else if z.re.is_singleton() && z.im.inf() < 0.0 && z.im.sup() > 0.0 {
        [NEGATIVE, POSITIVE]
            .map(|half| Complex::new(z.re, z.im.intersection(half)))
            .into()
    } else {
        smallvec![z]
    };
    let mut ys = [Interval::EMPTY; 3];
    for (y, z) in ys.iter_mut().zip(sides) {
        let mut args = args;
        args[i] = z;
        *y = f(args);
    }
    (ys, Decoration::Trv)
}

/// Returns an upper bound of |π / sin(π `z`)|², which is +∞ if `z` contains an integer.
fn pi_csc_sqr_bound(z: Complex) -> Interval {
    // |sin(π (x + i y))|² = sin²(π x) + sinh²(π y) (DLMF 4.21.41).
    let [x, y] = [z.re, z.im].map(|x| Interval::PI * x);
    (Interval::PI * recip_min(hypot(sin(x), sinh(y)))).sqr()
}

/// Returns enclosures of 1/Γ(`z`) and |1/Γ(`z`)|, where `z` must contain a point
/// at which Γ is defined.
fn recip_gamma(z: Complex) -> (Complex, Interval) {
    thread_local! {
        static CACHE: Cache<Complex, (Complex, Interval)> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, z, || {
        let z0 = z.mid();
        let g = Expansion::new(z, z0, false);
        let (w, mut abs, is_loose) = expand(g.recip_f, -g.l, [(-g.s, z - z0)], [g.h, Complex::ONE]);
        if is_loose {
            abs = abs.intersection(abs_gamma(z).recip());
        }
        (w.intersection(Complex::square(abs)), abs)
    })
}

/// Returns an upper bound of |ψ'(`z`)|, which is +∞ if `z` contains a pole of Γ.
fn trigamma_bound(z: Complex) -> Interval {
    // ψ'(z) = ∑ₖ 1 / (z + k)² for k = 0, 1, … (DLMF 5.15.1).
    hurwitz_zeta_bound(2.0, z, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{number, rect, samples, set};

    const INF: f64 = f64::INFINITY;

    #[test]
    fn beta_and_gamma_bounds() {
        // The bounds are compared with the ranges of samples.
        type Value = (Complex, Interval);
        let test = |(w, abs): Value, samples: &mut dyn Iterator<Item = Value>, max_ratio: f64| {
            let (w_range, abs_range) = samples
                .fold((Complex::EMPTY, Interval::EMPTY), |(v, r), (w, abs)| {
                    (v.convex_hull(w.mid()), r.convex_hull(abs))
                });
            for (w, range) in [(w.re, w_range.re), (w.im, w_range.im), (abs, abs_range)] {
                assert!(range.subset(w), "{w:?}, {range:?}");
                assert!(w.wid() < max_ratio * range.wid(), "{w:?}, {range:?}");
            }
        };

        for f in [gamma, recip_gamma] {
            for (z, r, max_ratio) in [
                ([2.5, 1.5], 0.05, 1.1),
                ([0.25, 0.5], 0.05, 1.3),
                ([-3.25, -2.0], 0.05, 1.2),
                ([40.0, 30.0], 0.05, 1.3),
                // The distance from the pole is twice the radius.
                ([-1.75, 0.0], 0.125, 3.5),
                ([5.0, 1.5], 1.0, 3.5),
            ] {
                let samples = samples(z, r);
                let w = f(rect(z, [r; 2]));
                test(w, &mut samples.into_iter().map(f), max_ratio);
            }
        }
        // 1/Γ is bounded around the poles of Γ.
        let samples_z = samples([-2.0, 0.0], 0.25);
        let w = recip_gamma(rect([-2.0, 0.0], [0.25; 2]));
        test(w, &mut samples_z.into_iter().map(recip_gamma), 3.0);

        for (a, ra, b, rb) in [
            ([0.5, 1.0], 0.05, [1.5, -2.0], 0.05),
            ([-1.25, 0.5], 0.05, [2.0, 0.0], 0.0),
            // The rectangle contains a zero, at a + b = -1.
            ([-0.25, 1.0], 0.05, [-0.75, -1.0], 0.0),
            // The poles of Γ(a) and Γ(a + b) cancel out.
            ([-4.0, 0.0], 0.05, [3.0, 0.0], 0.0),
        ] {
            let samples = samples(a, ra)
                .into_iter()
                .cartesian_product(samples(b, rb))
                .map(|(a, b)| beta([a, b]));
            let w = beta([rect(a, [ra; 2]), rect(b, [rb; 2])]);
            test(w, &mut samples.into_iter(), 1.5);
        }
    }

    #[test]
    fn beta_and_gamma_extreme_arguments() {
        let xs = [
            point(0.0),
            point(5e-324),
            point(-1e-140),
            point(-2.0),
            point(171.5),
            point(1e16),
            point(-1e160),
            // The exponents in the expansions of Γ are finite, but their sum overflows.
            point(4e307),
            point(f64::MAX),
            const_interval!(-1e-20, 1e-300),
            const_interval!(-3.0, 1e8),
            const_interval!(f64::MAX, f64::INFINITY),
            const_interval!(f64::NEG_INFINITY, f64::MIN),
            Interval::ENTIRE,
        ];
        let zs = xs
            .into_iter()
            .cartesian_product(xs)
            .map(|(x, y)| Complex::new(x, y))
            .filter(|z| z.im != I_ZERO || is_pole_free(z.re))
            .collect_vec();
        let is_defined = |(w, _): (Complex, Interval)| !(w.is_empty() || w.im.is_empty());
        for &a in &zs {
            assert!(is_defined(gamma(a)), "{a:?}");
            assert!(is_defined(recip_gamma(a)), "{a:?}");
            for &b in &zs {
                assert!(is_defined(beta([a, b])), "{a:?}, {b:?}");
            }
        }
        // The product of the factors f of the expansions overflows.
        let (w, _) = beta([number(-10.0, -1e-140), rect([-1e-60, 1e-9], [1e-64, 0.0])]);
        assert!(w.re.contains(2.928968253968254e131) && w.im.contains(1e140));
    }

    #[test]
    fn beta_and_gamma_poles() {
        let around = |x: f64| interval!(x - 0.001, x + 0.001).unwrap();
        let zero = &set(I_ZERO);
        let gamma = |x: Interval, y: Interval| {
            let [x, y] = [x, y].map(set);
            [
                x.re_gamma(&y, None),
                x.im_gamma(&y),
                x.abs_gamma(&y),
                x.re_recip_gamma(&y),
                x.im_recip_gamma(&y),
            ]
        };
        let beta = |a: Interval, b: Interval, c: Interval, d: Interval| {
            let [a, b, c, d] = [a, b, c, d].map(set);
            [
                a.re_beta(&b, &c, &d, None),
                a.im_beta(&b, &c, &d, None),
                a.abs_beta(&b, &c, &d, None),
            ]
        };
        let is_empty = |w: &TupperIntervalSet| w.iter().all(|w| w.x.is_empty());

        for w in gamma(point(-1.0), I_ZERO) {
            assert!(is_empty(&w) && w.decoration() == Decoration::Trv);
        }
        for w in gamma(around(-1.0), around(0.0)) {
            assert!(!is_empty(&w) && w.decoration() == Decoration::Trv);
        }
        for w in gamma(around(-1.0), around(0.5)) {
            assert_eq!(w.decoration(), Decoration::Com);
        }

        for w in beta(point(-1.0), I_ZERO, point(0.5), point(1.0)) {
            assert!(is_empty(&w) && w.decoration() == Decoration::Trv);
        }
        for w in beta(point(0.5), point(1.0), around(-1.0), around(0.0)) {
            assert!(!is_empty(&w) && w.decoration() == Decoration::Trv);
        }
        // On the vertical line through a pole, the real part has a finite limit,
        // and the imaginary part approaches -∞ on one side and +∞ on the other.
        let test = |re: &TupperIntervalSet, im: &TupperIntervalSet, limit: f64| {
            assert!(re.iter().all(|w| w.x.contains(limit) && w.x.wid() < 0.1));
            assert!(im.len() == 2 && im.iter().all(|w| w.x.mig() > 900.0));
        };
        let [re, im, ..] = gamma(point(-1.0), around(0.0));
        test(&re, &im, -0.42278433509846714);
        let [re, im, _] = beta(I_ZERO, around(0.0), point(0.5), I_ZERO);
        test(&re, &im, 1.3862943611198906);
        let [re, im, _] = beta(point(-0.5), I_ZERO, point(-1.0), around(0.0));
        test(&re, &im, -0.420558458320164);
        // On the horizontal line, the parts are exchanged.
        let [re, im, _] = beta(around(0.0), I_ZERO, point(1.0), point(1.0));
        test(&im, &re, -1.0766740474685812);
        // B(i y, i y) → 0 in the real part as y → 0.
        for w in &beta(I_ZERO, around(0.0), I_ZERO, around(0.0))[0] {
            assert!(w.x.contains(0.0) && w.x.wid() < 0.1);
        }

        // B(a, b) = 0 at a + b = -1.
        for w in beta(around(-0.25), around(1.0), point(-0.75), point(-1.0)) {
            assert_eq!(w.decoration(), Decoration::Com);
            assert!(w.iter().all(|w| w.x.contains(0.0) && w.x.mag() < 0.1));
        }

        // The values for real arguments agree with the real functions.
        let x = set(const_interval!(1.0, 2.0));
        assert_eq!(x.re_recip_gamma(zero), x.gamma(None).recip(None));
        for x in [around(-1.0), const_interval!(1.0, 2.0)] {
            let site = Some(Site::new(0));
            let [x, b] = [x, point(0.5)].map(set);
            assert_eq!(x.re_gamma(zero, site), x.gamma(site));
            assert_eq!(x.re_beta(zero, &b, zero, site), x.beta(&b, site));
            for v in [
                x.im_gamma(zero),
                x.im_recip_gamma(zero),
                x.im_beta(zero, &b, zero, site),
            ] {
                assert!(!v.is_empty() && v.iter().all(|v| v.x == I_ZERO));
            }
        }
    }

    #[test]
    fn beta_and_gamma_unbounded() {
        let above = |x: f64| interval!(x, INF).unwrap();
        let below = |x: f64| interval!(-INF, x).unwrap();
        let [half, one] = [point(0.5), point(1.0)];

        for (z, sup) in [
            (Complex::new(below(-10.0), one), 1e-6),
            (Complex::new(const_interval!(1.0, 2.0), above(20.0)), 1e-10),
            (
                Complex::new(const_interval!(-2.0, 1.0), below(-20.0)),
                1e-10,
            ),
        ] {
            assert!(gamma(z).1.sup() < sup, "{z:?}");
            assert!(recip_gamma(z).1.inf() > 1.0 / sup, "{z:?}");
        }
        let z = Complex::new(above(10.0), one);
        assert!(gamma(z).1.inf() > 1e5);
        assert!(recip_gamma(z).1.sup() < 1e-5);

        // |B(a, b)| ~ |Γ(b) a^-b| as |a| → ∞ if a is away from the poles.
        for a in [
            Complex::new(above(1e6), one),
            Complex::new(below(-1e6), one),
            Complex::new(half, above(1e6)),
            Complex::new(half, below(-1e6)),
        ] {
            for args in [[a, number(0.5, 1.0)], [number(0.5, 1.0), a]] {
                assert!(beta(args).1.sup() < 0.1, "{args:?}");
            }
            assert!(beta([a, number(-0.5, 0.0)]).1.inf() > 1e3, "{a:?}");
        }
        // The argument of B(a, 1/4) tends to ∓π/8 as Im(a) → ±∞.
        for x in [half, -half] {
            for a in [above(1e6), below(-1e6)].map(|y| Complex::new(x, y)) {
                let w = beta([a, number(0.25, 0.0)]).0;
                let im = if a.im.inf() > 0.0 { w.im } else { -w.im };
                assert!(w.re.inf() > -1e-10 && im.sup() < 1e-10, "{a:?}, {w:?}");
            }
        }
        let args = [one, -one].map(|y| Complex::new(above(20.0), y));
        assert!(beta(args).1.sup() < 1e-10);
        for args in [
            [above(20.0), below(-20.0)].map(|y| Complex::new(half, y)),
            [below(-20.0), above(20.0)].map(|y| Complex::new(const_interval!(0.5, 2.0), y)),
        ] {
            assert!(beta(args).1.sup() < 1e-20, "{args:?}");
        }
    }

    #[test]
    fn beta_and_gamma_values() {
        let test = |(w, abs): (Complex, Interval), re: f64, im: f64| {
            assert!(w.re.contains(re) && w.im.contains(im), "{re}, {im}: {w:?}");
            assert!(abs.contains(re.hypot(im)));
            assert!(
                w.wid().max(abs.wid()) < 1e-10 * abs.mag(),
                "{re}, {im}: {w:?}"
            );
        };

        for (z, [re, im], [recip_re, recip_im]) in [
            (
                number(2.5, 1.5),
                [0.3099362258407414, 0.7340842736214813],
                [0.4881345254683639, -1.1561471318365244],
            ),
            (
                number(0.25, 0.5),
                [0.5155244901350691, -1.3073259266318253],
                [0.26104269310174966, 0.6619818983969099],
            ),
            (
                number(-3.25, -2.0),
                [-0.002186475649553806, 0.0008721970182306943],
                [-394.5707413574032, -157.39641288172174],
            ),
            (
                number(-2.0, 1e-9),
                [0.46139216754923357, -499999999.99999994],
                [1.8455686701969344e-18, 2e-9],
            ),
            (
                number(100.0, 50.0),
                [4.619117222704737e150, -2.572563351619223e150],
                [1.652380101624456e-151, 9.202737855383598e-152],
            ),
            (
                number(-50.5, 10.0),
                [1.9473625465958333e-79, -1.7337116750401934e-78],
                [6.398056242474435e76, 5.696106677481404e77],
            ),
        ] {
            test(gamma(z), re, im);
            test(recip_gamma(z), recip_re, recip_im);
        }

        for (a, b, [re, im]) in [
            (
                number(0.5, 1.0),
                number(1.5, -2.0),
                [0.05644476319191532, -0.14715507073363468],
            ),
            (
                number(-1.25, 0.5),
                number(2.0, 0.0),
                [0.1103448275862069, 1.3241379310344827],
            ),
            (
                number(1000.0, 1.0),
                number(0.5, 0.0),
                [0.05605689780877567, -2.8035449003374434e-5],
            ),
            // Γ(a), Γ(b), and Γ(a + b) overflow or underflow.
            (
                number(-200.5, 1.0),
                number(-3.25, 2.0),
                [-38644041.47568768, 2519149.0514909197],
            ),
            (
                number(300.0, 400.0),
                number(200.0, -100.0),
                [1.4480851063331492e-215, -1.4169676546821162e-216],
            ),
        ] {
            test(beta([a, b]), re, im);
            test(beta([b, a]), re, im);
        }
    }
}
