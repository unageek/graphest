//! Taylor models of functions of complex variables.

use crate::interval_set_ops::{
    complex::{
        arithmetic::Complex,
        disk::{exp_sup, Disk},
        gamma::{trigamma_bound, Expansion},
        I_ONE_HALF,
    },
    i,
};
use inari::Interval;
use std::{
    array::from_fn,
    ops::{Add, Mul, Neg, Sub},
};

/// A Taylor model of order 1 of a function f(x₁, …, xₙ) over a box, where n = `N`. For each point
/// of the box, f(x₁, …, xₙ) = c + ∑ᵢ pᵢ tᵢ for some numbers c, p₁, …, and pₙ in the disks, where
/// tᵢ is xᵢ minus its value at the center of the box, divided by the radius of the box in xᵢ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TaylorModel<const N: usize> {
    pub(super) c: Disk,
    p: [Disk; N],
}

impl<const N: usize> TaylorModel<N> {
    /// Returns the models of x₁, …, xₙ over the box `xs`.
    pub(super) fn variables(xs: [Complex; N]) -> [Self; N] {
        from_fn(|i| {
            let mut f = Self::from(Disk::from(xs[i].mid()));
            f.p[i] = Disk::new(Disk::from(xs[i]).rad(), 0.0, 0.0);
            f
        })
    }

    /// Returns an approximate value of f at the center of the box, as the real and imaginary parts.
    pub(super) fn center(self) -> [f64; 2] {
        let z = Complex::from(self.c);
        [z.re.mid(), z.im.mid()]
    }

    /// Returns an enclosure of the values of f over `xs`, which must be the box
    /// of the model, and whose radii must not overflow. It is tighter than that of [`Self::range`],
    /// which replaces the box with disks.
    pub(super) fn eval(self, xs: [Complex; N]) -> Complex {
        xs.into_iter()
            .zip(self.p)
            .fold(self.c.into(), |w: Complex, (x, p)| {
                w + Complex::from(p) * ((x - x.mid()) * i(Disk::from(x).rad()).recip())
            })
    }

    pub(super) fn exp(self) -> Self {
        // |eᵗ - 1 - t| ≤ |t|² e^|t| / 2.
        let w = self.c.exp();
        let t = self.linear();
        self.compose(w, w, w * t.sqr() * (exp_sup(t.rad()) / 2.0))
    }

    /// Returns the model of (eᶠ - 1) / f, which is 1 at f = 0, or [`None`] if the box is too wide.
    pub(super) fn exprel(self) -> Option<Self> {
        const N: i32 = 24;
        let f = self.range();
        if f.mig() >= 1.0 || f.mag() > f64::from(N) / 2.0 {
            return Some((self.exp() - 1.0) * self.recip()?);
        }
        // The function is ∑ₖ fᵏ / (k + 1)! for k = 0, 1, ….
        let sum = (1..N).rev().fold(Self::from(1.0), |sum, k| {
            sum * self * Disk::rounded(1.0 / f64::from(k + 1), 0.0, 0.0) + 1.0
        });
        // Since |f| ≤ N / 2, the sum of the terms for k ≥ N is at most twice the first one of them.
        let rest = (1..=N).fold(Disk::from(2.0), |t, k| t * f / f64::from(k + 1));
        Some(sum + rest.centered())
    }

    /// Returns `true` if [`Self::range`] is bounded.
    pub(super) fn is_bounded(&self) -> bool {
        self.range().rad().is_finite()
    }

    /// Returns `true` if the error of the model is small compared with its first-order terms
    /// or with f.
    pub(super) fn is_tight(&self) -> bool {
        self.c.rad() < (0.5 * self.linear().rad()).max(1e-12 * self.c.mag())
    }

    /// Returns a disk centered at 0 that contains the values of ∑ᵢ pᵢ tᵢ.
    pub(super) fn linear(self) -> Disk {
        self.p
            .into_iter()
            .map(Disk::centered)
            .fold(Disk::from(0.0), Add::add)
    }

    /// Returns the model of the analytic branch of log f that has the principal value
    /// at the center of c, or [`None`] if f can be 0.
    pub(super) fn ln(self) -> Option<Self> {
        // |log(c + t) - log(c) - t/c| ≤ |t|² / (2 min |c + t|²).
        let e = (self.linear() * self.range().recip()?).sqr() / 2.0;
        Some(self.compose(self.c.ln()?, self.c.recip()?, e))
    }

    /// Returns a number g and the model of l for which Γ(f) = g eˡ, or [`None`] if Re(f)
    /// can be less than 1/2.
    pub(super) fn ln_gamma(self) -> Option<(Disk, Self)> {
        // |log Γ(c + t) - log Γ(c) - ψ(c) t| ≤ |t|² max |ψ'(c + t)| / 2.
        let z = Complex::from(self.range());
        if z.re.inf() < 0.5 {
            return None;
        }
        let g = Expansion::stirling(self.c);
        let e = self.linear().abs().sqr() * trigamma_bound(z) * I_ONE_HALF;
        Some((g.f, self.compose(g.l, g.s, Disk::disk(e))))
    }

    /// Returns the model of i f.
    pub(super) fn mul_i(self) -> Self {
        Self {
            c: self.c.mul_i(),
            p: self.p.map(Disk::mul_i),
        }
    }

    /// Returns the model of f⁻ˢ.
    pub(super) fn power(self, s: Self) -> Option<Self> {
        Some((-s * self.ln()?).exp())
    }

    /// Returns a disk that contains the values of f.
    pub(super) fn range(self) -> Disk {
        self.c + self.linear()
    }

    pub(super) fn recip(self) -> Option<Self> {
        // 1/(c + t) = 1/c - t/c² + t² / (c² (c + t)).
        let w = self.c.recip()?;
        let e = (self.linear() * w).sqr() * self.range().recip()?;
        Some(self.compose(w, -w.sqr(), e))
    }

    /// Returns the model of g(f), where `value` and `derivative` are g(c) and g'(c), and
    /// `e` contains g(c + t) - g(c) - g'(c) t for t = ∑ᵢ pᵢ tᵢ.
    fn compose(self, value: Disk, derivative: Disk, e: Disk) -> Self {
        Self {
            c: value + e,
            p: self.p.map(|p| p * derivative),
        }
    }
}

impl<const N: usize> Add for TaylorModel<N> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            c: self.c + rhs.c,
            p: from_fn(|i| self.p[i] + rhs.p[i]),
        }
    }
}

impl<const N: usize> Add<Disk> for TaylorModel<N> {
    type Output = Self;

    fn add(self, rhs: Disk) -> Self {
        Self {
            c: self.c + rhs,
            ..self
        }
    }
}

impl<const N: usize> Add<f64> for TaylorModel<N> {
    type Output = Self;

    fn add(self, rhs: f64) -> Self {
        self + Disk::from(rhs)
    }
}

impl<const N: usize> From<Disk> for TaylorModel<N> {
    fn from(c: Disk) -> Self {
        Self {
            c,
            p: [Disk::from(0.0); N],
        }
    }
}

impl<const N: usize> From<f64> for TaylorModel<N> {
    fn from(x: f64) -> Self {
        Self::from(Disk::from(x))
    }
}

impl<const N: usize> Mul for TaylorModel<N> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self {
            c: self.c * rhs.c + self.linear() * rhs.linear(),
            p: from_fn(|i| self.c * rhs.p[i] + self.p[i] * rhs.c),
        }
    }
}

impl<const N: usize> Mul<Disk> for TaylorModel<N> {
    type Output = Self;

    fn mul(self, rhs: Disk) -> Self {
        Self {
            c: self.c * rhs,
            p: self.p.map(|p| p * rhs),
        }
    }
}

impl<const N: usize> Mul<f64> for TaylorModel<N> {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self {
            c: self.c * rhs,
            p: self.p.map(|p| p * rhs),
        }
    }
}

impl<const N: usize> Neg for TaylorModel<N> {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            c: -self.c,
            p: self.p.map(|p| -p),
        }
    }
}

impl<const N: usize> Sub for TaylorModel<N> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl<const N: usize> Sub<f64> for TaylorModel<N> {
    type Output = Self;

    fn sub(self, rhs: f64) -> Self {
        self + -rhs
    }
}

/// Returns e such that f(z + t) - f(z) - f'(z) t ∈ f'(z) e for |t| ≤ r, where f is an analytic
/// function such that |f''| ≤ q |f'| on the line segment from z to z + t, or [`None`] if e is
/// unbounded.
pub(super) fn linearization_error(q: Interval, r: Interval) -> Option<Disk> {
    // |f'(z + t)| ≤ |f'(z)| e^(q r).
    let growth = exp_sup((q * r).sup());
    growth
        .is_finite()
        .then(|| Disk::disk(i(growth) * q * r.sqr() * I_ONE_HALF))
}

/// Returns the truncation error of a sum to aim for over the box of `x` and `y`,
/// relative to its terms.
pub(super) fn target_error<const N: usize>(x: TaylorModel<N>, y: TaylorModel<N>) -> f64 {
    let rad = (x.linear() + y.linear()).rad();
    // The error need not be much smaller than that of the models, which is proportional to `rad`²,
    // or the linear terms, which are proportional to `rad`.
    (rad * rad.max(1e-3)).clamp(1e-17, 1e-2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{rect, samples};

    #[test]
    fn taylor_model_functions() {
        let (s0, a0) = ([0.0, 0.0], [1.0, 0.0]);
        let models = |s: Complex, a: Complex| {
            let [s, a] = TaylorModel::variables([s, a]);
            let (g, l) = (a + 1.0).ln_gamma().unwrap();
            [
                s * s,
                s.exp(),
                s.exprel().unwrap(),
                a.ln().unwrap(),
                l + g.ln().unwrap(),
                a.recip().unwrap(),
            ]
        };
        for r in [0.5, 0.0625] {
            let (s_box, a_box) = (rect(s0, [r; 2]), rect(a0, [r; 2]));
            let ws = models(s_box, a_box);
            for (s, a) in samples(s0, r).into_iter().zip(samples(a0, r)) {
                let [t0, t1] = [(s, s_box), (a, a_box)]
                    .map(|(z, x)| Disk::from(z - x.mid()) / Disk::from(x).rad());
                for (w, v) in ws.iter().zip(models(s, a)) {
                    let w = Complex::from(w.c + w.p[0] * t0 + w.p[1] * t1);
                    let v = Complex::from(v.range());
                    assert!(
                        v.re.subset(w.re) && v.im.subset(w.im),
                        "{s:?}, {a:?}: {w:?}"
                    );
                }
            }
        }
    }
}
