//! Interval arithmetic for complex numbers.

use crate::{
    arb_interval_set_ops::{atan2, cos, exp, sin},
    ast::ComplexPart,
    interval_set_ops::{
        complex::{extend, ln_hypot, re_recip, re_sqrt, recip_parts, split_at_pole},
        hypot, point, I_ONE, I_TWO, I_ZERO,
    },
};
use inari::{interval, DecInterval, Interval};
use std::ops::{Add, Mul, Neg, Sub};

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
