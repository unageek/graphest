//! Interval arithmetic for complex numbers.

use super::*;
use crate::arb_interval_set_ops::{cos, exp, sin};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The rectangle { x + i y | x ∈ `re`, y ∈ `im` }.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Complex {
    pub(super) re: Interval,
    pub(super) im: Interval,
}

impl Complex {
    pub(super) const EMPTY: Self = Self::new(Interval::EMPTY, Interval::EMPTY);
    pub(super) const ENTIRE: Self = Self::new(Interval::ENTIRE, Interval::ENTIRE);
    pub(super) const I: Self = Self::new(I_ZERO, I_ONE);
    pub(super) const ONE: Self = Self::new(I_ONE, I_ZERO);
    pub(super) const ZERO: Self = Self::new(I_ZERO, I_ZERO);

    pub(super) const fn new(re: Interval, im: Interval) -> Self {
        Self { re, im }
    }

    pub(super) fn abs(self) -> Interval {
        hypot(self.re, self.im)
    }

    /// Bisects `self` along its longer side, or along the real one if the imaginary one
    /// is unbounded. The real one must be bounded.
    pub(super) fn bisect(self) -> [Self; 2] {
        let Self { re, im } = self;
        let bisect = |x: Interval| {
            let m = x.mid();
            [
                interval!(x.inf(), m).unwrap(),
                interval!(m, x.sup()).unwrap(),
            ]
        };
        if im.is_common_interval() && im.wid() > re.wid() {
            bisect(im).map(|im| Self::new(re, im))
        } else {
            bisect(re).map(|re| Self::new(re, im))
        }
    }

    pub(super) fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Returns `true` if `self` contains the real number `x`.
    pub(super) fn contains(self, x: f64) -> bool {
        self.re.contains(x) && self.im.contains(0.0)
    }

    pub(super) fn convex_hull(self, rhs: Self) -> Self {
        Self::new(self.re.convex_hull(rhs.re), self.im.convex_hull(rhs.im))
    }

    pub(super) fn exp(self) -> Self {
        let abs = exp(self.re);
        Self::new(abs * cos(self.im), abs * sin(self.im))
    }

    pub(super) fn intersection(self, rhs: Self) -> Self {
        Self::new(self.re.intersection(rhs.re), self.im.intersection(rhs.im))
    }

    pub(super) fn is_empty(self) -> bool {
        self.re.is_empty()
    }

    /// Returns the principal value of log(`self`).
    pub(super) fn ln(self) -> Self {
        Self::new(ln_hypot(self.re, self.im), atan2(self.im, self.re))
    }

    pub(super) fn mid(self) -> Self {
        Self::new(point(self.re.mid()), point(self.im.mid()))
    }

    pub(super) fn part(self, part: ComplexPart) -> Interval {
        match part {
            ComplexPart::Abs => self.abs(),
            ComplexPart::Im => self.im,
            ComplexPart::Re => self.re,
        }
    }

    /// Returns 1/`self`, or [`None`] if `self` contains 0.
    pub(super) fn recip(self) -> Option<Self> {
        Some(Self::new(
            unless_pole(self.re, self.im, re_recip)?,
            -unless_pole(self.im, self.re, re_recip)?,
        ))
    }

    /// Returns an enclosure of 1/z for nonzero z in `self`, which must contain a nonzero number.
    pub(super) fn recip_hull(self) -> Self {
        let [re, im] = recip_parts(self.re, self.im).map(|[r0, r1]| r0.convex_hull(r1));
        Self::new(re, im)
    }

    pub(super) fn sqr(self) -> Self {
        Self::new(self.re.sqr() - self.im.sqr(), I_TWO * self.re * self.im)
    }

    /// Returns √`self`, or [`None`] if `self` intersects (-∞, 0].
    pub(super) fn sqrt(self) -> Option<Self> {
        let Self { re, im } = self;
        if re.inf() <= 0.0 && im.contains(0.0) {
            return None;
        }
        // Im(√z) = Re(√(-conj(z))) for Im(z) ≥ 0.
        let [im0, im1] = extend(im, 0, |y, _| re_sqrt(-re, y));
        Some(Self::new(re_sqrt(re, im.abs()), im0.convex_hull(im1)))
    }

    /// Returns a square that contains the disk of radius `r` centered at 0.
    pub(super) fn square(r: Interval) -> Self {
        let x = interval!(-r.sup(), r.sup()).unwrap();
        Self::new(x, x)
    }

    /// Returns the length of the longer side of `self`, or NaN if it is empty.
    pub(super) fn wid(self) -> f64 {
        self.re.wid().max(self.im.wid())
    }
}

impl Add for Complex {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Mul for Complex {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Mul<Interval> for Complex {
    type Output = Self;

    fn mul(self, rhs: Interval) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

impl Neg for Complex {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl Sub for Complex {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

/// The disk { z | |z - c| ≤ `rad` }, where c = `re` + i `im`, or the whole plane
/// if `rad` is not finite.
///
/// The operations are faster than those of [`Complex`] and commute with rotations,
/// but a disk is a wider enclosure of a rectangle.
#[derive(Clone, Copy, Debug)]
pub(super) struct Disk {
    re: f64,
    im: f64,
    rad: f64,
}

impl Disk {
    pub(super) const ENTIRE: Self = Self::new(0.0, 0.0, f64::INFINITY);

    /// [`Disk::abs_center`] returns this number if |c| is less than it.
    const MIN_ABS: f64 = 1e-140;

    /// The largest relative error of a floating-point operation that does not underflow.
    const U: f64 = 0.5 * f64::EPSILON;

    /// Upper bounds are multiplied, and lower bounds are divided, by this number to account for
    /// the rounding errors in their calculation.
    const UP: f64 = 1.0 + 32.0 * Self::U;

    pub(super) const fn new(re: f64, im: f64, rad: f64) -> Self {
        Self { re, im, rad }
    }

    /// Returns an enclosure of |z| over the disk.
    pub(super) fn abs(self) -> Interval {
        if self.rad.is_finite() {
            interval!(self.mig().max(0.0), self.mag()).unwrap()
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
        let [x, y] = [self.re, self.im].map(point);
        let [a, b] = [I_ONE + y, I_ONE - y];
        let x2 = x.sqr();
        let re = atan2(I_TWO * x, a * b - x2);
        let im = ln((x2 + a.sqr()) / (x2 + b.sqr()));
        let center = Self::from(Complex::new(re, im * I_ONE_HALF)) / 2.0;
        // |tan⁻¹(z) - tan⁻¹(c)| ≤ |z - c| / min |1 + z²|.
        let slope = (Self::from(1.0) + self.sqr()).recip()?.mag();
        Some(center + Self::rounded(0.0, 0.0, self.rad * slope))
    }

    /// Returns the disk that consists of c.
    pub(super) fn center(self) -> Self {
        Self::new(self.re, self.im, 0.0)
    }

    pub(super) fn conj(self) -> Self {
        Self::new(self.re, -self.im, self.rad)
    }

    /// Returns the dot product of c and the center of `rhs` as vectors.
    pub(super) fn dot(self, rhs: Self) -> f64 {
        self.re * rhs.re + self.im * rhs.im
    }

    /// Returns the disk centered at 0 with the radius sup(`r`).
    pub(super) fn error(r: Interval) -> Self {
        Self::new(0.0, 0.0, r.sup())
    }

    /// Returns the analytic branch of log(`self`) that has the principal value at c,
    /// or [`None`] if `self` contains 0 or is too close to it.
    pub(super) fn ln(self) -> Option<Self> {
        let center = Self::from(Complex::new(point(self.re), point(self.im)).ln());
        // |log(z) - log(c)| ≤ |z - c| / min |z|.
        let slope = self.recip()?.mag();
        Some(center + Self::rounded(0.0, 0.0, self.rad * slope))
    }

    /// Returns an upper bound of |z| over the disk.
    pub(super) fn mag(self) -> f64 {
        (self.abs_center() + self.rad) * Self::UP
    }

    /// Returns a lower bound of |z| over the disk, which can be negative or NaN.
    pub(super) fn mig(self) -> f64 {
        let abs = self.abs_center();
        if abs > Self::MIN_ABS && abs < f64::INFINITY {
            abs / Self::UP - self.rad * Self::UP
        } else {
            0.0
        }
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
        let min = self.mig();
        if min > 0.0 {
            // |1/z - 1/c| = |z - c| / (|c| |z|).
            let abs = self.abs_center();
            let abs2 = self.re * self.re + self.im * self.im;
            let rad = self.rad / (abs * min) + 4.0 * Self::U / abs;
            Some(Self::rounded(self.re / abs2, -self.im / abs2, rad))
        } else {
            None
        }
    }

    /// Returns the analytic branch of √`self` that has the principal value at c,
    /// or [`None`] if `self` contains 0 or is too close to it.
    pub(super) fn root(self) -> Option<Self> {
        let Self { re, im, rad: r } = self;
        let min = self.mig();
        if min > 0.0 {
            let abs = self.abs_center();
            let a = ((abs + re.abs()) / 2.0).sqrt();
            let b = im.abs() / (2.0 * a);
            let (re, im) = if re > 0.0 {
                (a, b.copysign(im))
            } else {
                (b, a.copysign(im))
            };
            // |√z - √c| ≤ ∫₀^r dt / (2 √(|c| - t)) = √|c| - √(|c| - r) = r / (√|c| + √(|c| - r)).
            let sqrt = abs.sqrt();
            let rad = r / (sqrt + min.sqrt()) + 4.0 * Self::U * sqrt;
            Some(Self::rounded(re, im, rad))
        } else {
            None
        }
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

    /// Returns an approximation of |c| with a relative error of at most 2⁻⁵¹,
    /// or an upper bound of it if it is outside the range [`Disk::MIN_ABS`, 10¹⁵⁰].
    fn abs_center(self) -> f64 {
        // The squares neither overflow nor underflow in the range.
        let abs = (self.re * self.re + self.im * self.im).sqrt();
        if abs <= 1e150 {
            abs.max(Self::MIN_ABS)
        } else {
            f64::INFINITY
        }
    }

    /// Creates a disk, given `rad` that does not account for the rounding errors
    /// in its calculation and the underflow in the calculation of the center.
    fn rounded(re: f64, im: f64, rad: f64) -> Self {
        Self::new(re, im, rad * Self::UP + f64::MIN_POSITIVE)
    }
}

impl Add for Disk {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let (re, im) = (self.re + rhs.re, self.im + rhs.im);
        let e = Self::U * (re.abs() + im.abs());
        Self::rounded(re, im, self.rad + rhs.rad + e)
    }
}

impl Div<f64> for Disk {
    type Output = Self;

    /// `rhs` must be positive.
    fn div(self, rhs: f64) -> Self {
        let (re, im) = (self.re / rhs, self.im / rhs);
        let e = Self::U * (re.abs() + im.abs());
        Self::rounded(re, im, self.rad / rhs + e)
    }
}

impl From<Complex> for Disk {
    fn from(z: Complex) -> Self {
        if !z.re.is_common_interval() || !z.im.is_common_interval() {
            return Self::ENTIRE;
        }
        let rad = hypot(point(z.re.rad()), point(z.im.rad())).sup();
        Self::new(z.re.mid(), z.im.mid(), rad)
    }
}

impl From<Disk> for Complex {
    fn from(z: Disk) -> Self {
        if z.rad.is_finite() {
            Self::new(point(z.re), point(z.im)) + Self::square(point(z.rad))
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
        let (a, b) = (self.abs_center(), rhs.abs_center());
        // By the Cauchy–Schwarz inequality, the errors of both parts are at most 2 u |a b|,
        // so that of the center is at most 2 √2 u |a b|.
        let e = 3.0 * Self::U * a * b;
        let rad = a * rhs.rad + b * self.rad + self.rad * rhs.rad + e;
        Self::rounded(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
            rad,
        )
    }
}

impl Mul<f64> for Disk {
    type Output = Self;

    /// `rhs` must be positive.
    fn mul(self, rhs: f64) -> Self {
        let (re, im) = (self.re * rhs, self.im * rhs);
        let e = Self::U * (re.abs() + im.abs());
        Self::rounded(re, im, self.rad * rhs + e)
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

/// Returns an enclosure of `part` of z from those of z and |z|.
pub(super) fn part_of((z, abs): (Complex, Interval), part: ComplexPart) -> Interval {
    match part {
        ComplexPart::Abs => abs,
        _ => z.part(part),
    }
}

/// Returns [0, 1 / inf(`x`)] for nonnegative `x`.
pub(super) fn recip_min(x: Interval) -> Interval {
    interval!(x.inf(), f64::INFINITY).unwrap().recip()
}

/// Returns an enclosure of f(`x`, |`y`|), or [`None`] if `x` × `y` contains (0, 0);
/// see [`split_at_pole`] for `f`.
pub(super) fn unless_pole(
    x: Interval,
    y: Interval,
    f: impl Fn(Interval, Interval) -> Interval,
) -> Option<Interval> {
    if x.contains(0.0) && y.contains(0.0) {
        return None;
    }
    let (z, _) = split_at_pole(DecInterval::new(x), DecInterval::new(y), f);
    Some(z.interval().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_functions() {
        let contains = |w: Disk, z: Disk| (z.re - w.re).hypot(z.im - w.im) + z.rad <= w.rad;
        for (c, re, im) in [
            ([0.25, 0.5], 0.3143981432077165, 0.500370000052531),
            ([-0.6, 0.7], -0.7232206661240676, 0.4942906731398544),
        ] {
            let w = Disk::new(c[0], c[1], 0.0).atan().unwrap();
            assert!(w.rad < 1e-15 && contains(w, Disk::new(re, im, 0.0)));

            for f in [Disk::atan, Disk::ln, Disk::recip, Disk::root] {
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
    }

    #[test]
    fn disk_recip() {
        // The square of the center overflows.
        assert!(Disk::new(1e160, 0.0, 0.0).recip().is_none());
    }
}
