//! Disk arithmetic for complex numbers.
//!
//! The center of the result of an operation is rounded to the nearest, and a bound of its error
//! is added to the radius. In the calculation of bounds, [`up`] or [`down`] is applied to the result
//! of every single operation.

use crate::{
    arb::Acb,
    arb_interval_set_ops::{atan2, complex_exp_at, complex_ln_at, exp, ln},
    interval_set_ops::{
        complex::{arithmetic::Complex, I_ONE_HALF},
        i, I_ONE, I_TWO,
    },
};
use inari::{const_interval, interval, Interval};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The disk { z | |z - c| ≤ `rad` }, where c = `re` + i `im`, or the whole plane
/// if `rad` is not finite.
///
/// The operations are faster than those of [`Complex`] and commute with rotations,
/// but a disk is a wider enclosure of a rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Disk {
    re: f64,
    im: f64,
    rad: f64,
}

impl Disk {
    pub(super) const ENTIRE: Self = Self::new(0.0, 0.0, f64::INFINITY);

    /// The largest relative error u of a floating-point operation that does not underflow.
    const U: f64 = 0.5 * f64::EPSILON;

    pub(super) const fn new(re: f64, im: f64, rad: f64) -> Self {
        Self { re, im, rad }
    }

    /// Returns the disk centered at 0 with the radius sup(`r`).
    #[allow(clippy::self_named_constructors)]
    pub(super) fn disk(r: Interval) -> Self {
        Self::new(0.0, 0.0, r.sup())
    }

    /// Returns an enclosure of |z| over the disk.
    pub(super) fn abs(self) -> Interval {
        if self.rad.is_finite() {
            interval!(self.mig(), self.mag()).unwrap()
        } else {
            const_interval!(0.0, f64::INFINITY)
        }
    }

    /// Returns the argument of c.
    pub(super) fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    /// Returns the analytic branch of tan⁻¹(`self`) that has the principal value at c,
    /// or [`None`] if `self` contains i or -i or is too close to them. |c| must be at most 1.
    pub(super) fn atan(self) -> Option<Self> {
        // DLMF 4.23.36
        let [x, y] = [self.re, self.im].map(i);
        let [a, b] = [I_ONE + y, I_ONE - y];
        let x2 = x.sqr();
        let re = atan2(I_TWO * x, a * b - x2);
        let im = ln((x2 + a.sqr()) / (x2 + b.sqr()));
        let center = Self::from(Complex::new(re, im * I_ONE_HALF)) / 2.0;
        // |tan⁻¹(z) - tan⁻¹(c)| ≤ |z - c| / min |1 + z²|.
        let slope = (Self::from(1.0) + self.sqr()).recip()?.mag();
        Some(center + Self::new(0.0, 0.0, up(self.rad * slope)))
    }

    /// Returns the disk that consists of c.
    pub(super) fn center(self) -> Self {
        Self::new(self.re, self.im, 0.0)
    }

    /// Returns a disk centered at 0 that contains `self`.
    pub(super) fn centered(self) -> Self {
        Self::new(0.0, 0.0, self.mag())
    }

    pub(super) fn conj(self) -> Self {
        Self::new(self.re, -self.im, self.rad)
    }

    /// Returns the dot product of c and the center of `rhs` as vectors.
    pub(super) fn dot(self, rhs: Self) -> f64 {
        self.re * rhs.re + self.im * rhs.im
    }

    pub(super) fn exp(self) -> Self {
        let center = Self::from(complex_exp_at(self.re, self.im));
        // |exp(z) - exp(c)| ≤ |exp(c)| (exp(|z - c|) - 1) ≤ |exp(c)| |z - c| exp(|z - c|).
        let slope = up(center.mag() * exp_sup(self.rad));
        center + Self::new(0.0, 0.0, up(self.rad * slope))
    }

    /// Returns the analytic branch of log(`self`) that has the principal value at c,
    /// or [`None`] if `self` contains 0 or is too close to it.
    pub(super) fn ln(self) -> Option<Self> {
        let center = Self::from(complex_ln_at(self.re, self.im));
        // |log(z) - log(c)| ≤ |z - c| / min |z|.
        let slope = self.recip()?.mag();
        Some(center + Self::new(0.0, 0.0, up(self.rad * slope)))
    }

    /// Returns an upper bound of |z| over the disk.
    pub(super) fn mag(self) -> f64 {
        let (_, abs) = self.abs_center();
        up(abs + self.rad)
    }

    /// Returns a lower bound of |z| over the disk.
    pub(super) fn mig(self) -> f64 {
        let (abs, _) = self.abs_center();
        down(abs - self.rad)
    }

    /// Returns i `self`.
    pub(super) fn mul_i(self) -> Self {
        Self::new(-self.im, self.re, self.rad)
    }

    pub(super) fn rad(self) -> f64 {
        self.rad
    }

    /// Returns 1/`self`, or [`None`] if `self` contains 0 or is too close to it.
    pub(super) fn recip(self) -> Option<Self> {
        let abs2 = self.re * self.re + self.im * self.im;
        let w = Self::new(self.re / abs2, -self.im / abs2, 0.0);
        // |1/z - w| = |1 - w z| / |z|.
        let rad = up((Self::from(1.0) - w * self).mag() / self.mig());
        rad.is_finite().then_some(Self { rad, ..w })
    }

    /// Returns the analytic branch of √`self` that has the principal value at c,
    /// or [`None`] if `self` contains 0 or is too close to it.
    pub(super) fn root(self) -> Option<Self> {
        let Self { re, im, rad: r } = self;
        let min = self.mig();
        if min == 0.0 {
            return None;
        }
        let a = (((re * re + im * im).sqrt() + re.abs()) / 2.0).sqrt();
        let b = im.abs() / (2.0 * a);
        let w = if re > 0.0 {
            Self::new(a, b.copysign(im), 0.0)
        } else {
            Self::new(b, a.copysign(im), 0.0)
        };
        // |√c - w| = |c - w²| / |√c + w| ≤ |c - w²| / |w|, since the corresponding parts of √c and w
        // do not have opposite signs.
        let e = up((self.center() - w.sqr()).mag() / w.mig());
        // |√z - √c| ≤ ∫₀^r dt / (2 √(|c| - t)) = √|c| - √(|c| - r) = r / (√|c| + √(|c| - r)).
        let (abs, _) = self.abs_center();
        let rad = up(up(r / down(down(abs.sqrt()) + down(min.sqrt()))) + e);
        rad.is_finite().then_some(Self { rad, ..w })
    }

    /// Returns a disk that contains the one with the radius `rad` centered at c, where `re` and `im`
    /// are the rounded results of single operations for the parts of c.
    pub(super) fn rounded(re: f64, im: f64, rad: f64) -> Self {
        // Underflow causes errors much less than `f64::MIN_POSITIVE`.
        let e = up(up(Self::U * up(re.abs() + im.abs())) + f64::MIN_POSITIVE);
        Self::new(re, im, up(rad + e))
    }

    pub(super) fn sqr(self) -> Self {
        self * self
    }

    /// Returns √`self`, or [`None`] if `self` intersects (-∞, 0] or is too close to it.
    pub(super) fn sqrt(self) -> Option<Self> {
        if self.re > 0.0 || self.im.abs() > self.rad {
            self.root()
        } else {
            None
        }
    }

    /// Returns a lower bound and an upper bound of |c|.
    fn abs_center(self) -> (f64, f64) {
        let (x2, y2) = (self.re * self.re, self.im * self.im);
        (
            down(down(down(x2) + down(y2)).sqrt()),
            up(up(up(x2) + up(y2)).sqrt()),
        )
    }
}

impl Add for Disk {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let (re, e) = two_sum(self.re, rhs.re);
        let (im, f) = two_sum(self.im, rhs.im);
        Self::new(re, im, up(up(self.rad + rhs.rad) + up(e.abs() + f.abs())))
    }
}

impl Div<f64> for Disk {
    type Output = Self;

    /// `rhs` must be positive.
    fn div(self, rhs: f64) -> Self {
        let (re, im) = (self.re / rhs, self.im / rhs);
        Self::rounded(re, im, up(self.rad / rhs))
    }
}

impl From<Acb> for Disk {
    fn from(z: Acb) -> Self {
        let (x, y) = (z.real(), z.imag());
        let (re, im) = (x.mid(), y.mid());
        Self::rounded(re, im, up(x.rad() + y.rad()))
    }
}

impl From<Complex> for Disk {
    fn from(z: Complex) -> Self {
        if !z.re.is_common_interval() || !z.im.is_common_interval() {
            return Self::ENTIRE;
        }
        let rad = Self::new(z.re.rad(), z.im.rad(), 0.0).mag();
        Self::new(z.re.mid(), z.im.mid(), rad)
    }
}

impl From<Disk> for Complex {
    fn from(z: Disk) -> Self {
        if z.rad.is_finite() {
            Self::new(i(z.re), i(z.im)) + Self::square(i(z.rad))
        } else {
            Self::ENTIRE
        }
    }
}

impl From<f64> for Disk {
    fn from(x: f64) -> Self {
        Self::new(x, 0.0, 0.0)
    }
}

impl Mul for Disk {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let ((_, a), (_, b)) = (self.abs_center(), rhs.abs_center());
        // Let z and w be the centers. Rounding the products with Im(z) causes an error of
        // at most u |Im(z) w|, and rounding the parts of the result causes one of at most
        // u (1 + u) |z w|. Their sum is less than 2.5 u |z w|, except for the errors caused by
        // underflow, which are much less than `f64::MIN_POSITIVE`.
        let e = up(up(up(2.5 * Self::U * a) * b) + f64::MIN_POSITIVE);
        let rad = up(up(a * rhs.rad) + up(self.rad * up(b + rhs.rad)));
        Self::new(
            self.re.mul_add(rhs.re, -(self.im * rhs.im)),
            self.re.mul_add(rhs.im, self.im * rhs.re),
            up(rad + e),
        )
    }
}

impl Mul<f64> for Disk {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        let (re, im) = (self.re * rhs, self.im * rhs);
        Self::rounded(re, im, up(self.rad * rhs.abs()))
    }
}

impl Neg for Disk {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im, self.rad)
    }
}

impl Sub for Disk {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

/// Returns a lower bound of max(t, 0) for the exact result t of an operation, given
/// the rounded result `x`. If `x` is NaN, 0 is returned.
fn down(x: f64) -> f64 {
    x.next_down().max(0.0)
}

/// Returns an upper bound of exp(x). x must be nonnegative or NaN.
pub(super) fn exp_sup(x: f64) -> f64 {
    if x <= 1.0 {
        up(1.0 + up(x * up(1.0 + x)))
    } else {
        exp(interval!(0.0, x).unwrap_or(Interval::ENTIRE)).sup()
    }
}

/// Returns the sum of `a` and `b` rounded to the nearest and its error, which is exact
/// if nothing overflows, and is not finite otherwise (Knuth's TwoSum).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

/// Returns an upper bound of the exact result t ≥ 0 of an operation, given the rounded result `x`.
/// If `x` is NaN, it is returned. [`f64::next_up`] also gives an upper bound, but takes more time.
fn up(x: f64) -> f64 {
    x.mul_add(1.0 + f64::EPSILON, f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use itertools::iproduct;
    use rug::{Integer, Rational};

    #[test]
    fn disk_functions() {
        let contains = |w: Disk, z: Disk| (z.re - w.re).hypot(z.im - w.im) + z.rad <= w.rad;
        for (c, re, im) in [
            ([0.25, 0.5], 0.3143981432077165, 0.500370000052531),
            ([-0.6, 0.7], -0.7232206661240676, 0.4942906731398544),
        ] {
            let w = Disk::new(c[0], c[1], 0.0).atan().unwrap();
            assert!(w.rad < 1e-15 && contains(w, Disk::new(re, im, 0.0)));

            let exp = |z: Disk| Some(z.exp());
            for f in [Disk::atan, exp, Disk::ln, Disk::recip, Disk::root] {
                let w = f(Disk::new(c[0], c[1], 0.25)).unwrap();
                assert!(w.rad < 1.5);
                for k in 0..16 {
                    let (sin, cos) = (k as f64).sin_cos();
                    let z = Disk::new(c[0] + 0.2499 * cos, c[1] + 0.2499 * sin, 0.0);
                    assert!(contains(w, f(z).unwrap()));
                }
            }
        }
        assert!(Disk::new(0.0, 1.0, 0.1).atan().is_none());
        assert!(Disk::new(0.1, 0.0, 0.2).root().is_none());
    }

    #[test]
    fn disk_rounding() {
        // The results are compared with those for numbers on the boundaries of the operands,
        // which are calculated exactly.
        type Exact = [Rational; 2];
        let exact = |x: f64| Rational::from_f64(x).unwrap();
        let mul = |[a, b]: &Exact, [x, y]: &Exact| -> Exact {
            [
                Rational::from(a * x) - Rational::from(b * y),
                Rational::from(a * y) + Rational::from(b * x),
            ]
        };
        let sqr_abs = |[x, y]: &Exact| Rational::from(x * x) + Rational::from(y * y);
        let contains = |w: Disk, [x, y]: &Exact| {
            let d = [x - exact(w.re), y - exact(w.im)];
            sqr_abs(&d) <= exact(w.rad).square()
        };
        let check = |w: Disk, z: &Exact| assert!(!w.rad.is_finite() || contains(w, z), "{w:?}");

        let directions = [(1, 0), (-1, 0), (3, 4)].map(|(x, y)| {
            let r = Integer::from(x * x + y * y).sqrt();
            [x, y].map(|x| Rational::from((x, r.clone())))
        });
        // The products, the reciprocals, and the square roots of some of these have errors of
        // more than 1.9 u, 2.6 u, and 1.5 u, respectively.
        let centers = [
            (0.0, 0.0),
            (5e-324, 0.0),
            (1e-310, -7e-311),
            (1e-160, 0.0),
            (0.01, 0.53),
            (0.05, -0.95),
            (0.12, 0.38),
            (0.7, 0.0),
            (1.4271, 0.0457),
            (1e16, -3e15),
            (1e153, 0.0),
            (1e200, 1e200),
        ];
        let disks = iproduct!(centers, [0.0, 1e-17, 0.3, 1e30])
            .map(|((x, y), r)| Disk::new(x, y, if x > 0.0 { x * r } else { r }))
            .collect::<Vec<_>>();
        for (d, &z) in iproduct!(&directions, &disks) {
            let on_boundary = |z: Disk| -> Exact {
                let [x, y] = d.each_ref().map(|d| d * exact(z.rad));
                [x + exact(z.re), y + exact(z.im)]
            };
            let z1 = on_boundary(z);
            for &w in &disks {
                let w1 = on_boundary(w);
                let [x, y] = [0, 1].map(|i| Rational::from(&z1[i] + &w1[i]));
                check(z + w, &[x, y]);
                check(z * w, &mul(&z1, &w1));
            }
            for k in [1e-200, 0.3, 1e200] {
                check(z * -k, &z1.each_ref().map(|x| -(x * exact(k))));
                check(z / k, &z1.each_ref().map(|x| x / exact(k)));
            }
            let abs2 = sqr_abs(&z1);
            assert!(exact(z.mig()).square() <= abs2);
            assert!(z.mag().is_infinite() || abs2 <= exact(z.mag()).square());
            if let Some(w) = z.recip() {
                let [x, y] = &z1;
                check(w, &[x / abs2.clone(), -(y / abs2)]);
            }
            if let Some(w) = z.sqr().root() {
                check(w, &z1);
            }
            if let Some(w) = z.center().root() {
                // |z - w²| = |√z - w| |√z + w| for the centers z and w.
                let [w0, z0] = [w, z].map(|z| [z.re, z.im].map(exact));
                let [x, y] = mul(&w0, &w0);
                let max = exact(w.rad) * exact(2.0 * w.mag());
                assert!(sqr_abs(&[x - &z0[0], y - &z0[1]]) <= max.square());
            }
        }
    }
}
