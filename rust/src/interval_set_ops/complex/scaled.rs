//! [`Scaled`], which represents functions whose values can be out of the range of `f64`.

use crate::interval_set_ops::{
    complex::{arithmetic::Complex, disk::Disk, taylor_model::TaylorModel},
    i,
};
use inari::{interval, Interval};
use std::{
    f64::consts::LOG2_E,
    ops::{Add, Mul, Neg, Sub},
};

/// The product of `model` and 2^`exponent`, which neither overflows nor underflows
/// unless the exponent is extremely large.
#[derive(Clone, Copy, Debug)]
pub(super) struct Scaled<const N: usize> {
    pub(super) model: TaylorModel<N>,
    pub(super) exponent: i32,
}

impl<const N: usize> Scaled<N> {
    /// The maximum absolute value of the exponents of the results.
    pub(super) const MAX_EXPONENT: i32 = 1 << 24;

    /// Returns the constant model of the value at the center of the box.
    pub(super) fn center(self) -> Scaled<0> {
        Scaled {
            model: self.model.c.into(),
            exponent: self.exponent,
        }
    }

    /// Returns e^`x`, or [`None`] if `x` is too large.
    pub(super) fn exp(x: TaylorModel<N>) -> Option<Self> {
        let [re, _] = x.center();
        let k = (re * LOG2_E).round();
        if k.is_nan() || k.abs() > f64::from(Self::MAX_EXPONENT) {
            return None;
        }
        let k_ln_2 = Disk::from(Complex::ONE * (i(k) * Interval::LN_2));
        Some(Self {
            model: (x + -k_ln_2).exp(),
            exponent: k as i32,
        })
    }

    /// Returns enclosures of the value and its absolute value over the box `xs` of the model.
    pub(super) fn eval(self, xs: [Complex; N]) -> (Complex, Interval) {
        let w = self.model.eval(xs);
        let scale = |x| mul_pow2(x, self.exponent);
        // The distance between 0 and a disk can be larger than that between 0 and the rectangle.
        let abs = w.abs().intersection(self.model.range().abs());
        (Complex::new(scale(w.re), scale(w.im)), scale(abs))
    }

    /// Returns the model of the reciprocal, or [`None`] if the value can be 0.
    pub(super) fn recip(self) -> Option<Self> {
        Some(Self {
            model: self.model.recip()?,
            exponent: -self.exponent,
        })
    }

    /// Returns a model with the same value whose exponent is `exponent`, which must be
    /// at least `self.exponent`.
    fn with_exponent(self, exponent: i32) -> TaylorModel<N> {
        let k = self.exponent - exponent;
        if k >= -1000 {
            self.model * f64::from(k).exp2()
        } else {
            (self.model.range().centered() * (-1000.0f64).exp2()).into()
        }
    }

    /// Returns 0 with the least exponent, so that adding it preserves tiny values.
    pub(super) fn zero() -> Self {
        Self {
            model: TaylorModel::from(0.0),
            exponent: -Self::MAX_EXPONENT,
        }
    }
}

impl<const N: usize> Add for Scaled<N> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let exponent = self.exponent.max(rhs.exponent);
        Self {
            model: self.with_exponent(exponent) + rhs.with_exponent(exponent),
            exponent,
        }
    }
}

impl<const N: usize> From<TaylorModel<N>> for Scaled<N> {
    fn from(model: TaylorModel<N>) -> Self {
        Self { model, exponent: 0 }
    }
}

impl<const N: usize> Mul for Scaled<N> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self {
            model: self.model * rhs.model,
            exponent: self.exponent + rhs.exponent,
        }
    }
}

impl<const N: usize> Mul<TaylorModel<N>> for Scaled<N> {
    type Output = Self;

    fn mul(self, rhs: TaylorModel<N>) -> Self {
        Self {
            model: self.model * rhs,
            ..self
        }
    }
}

impl<const N: usize> Mul<Disk> for Scaled<N> {
    type Output = Self;

    fn mul(self, rhs: Disk) -> Self {
        Self {
            model: self.model * rhs,
            ..self
        }
    }
}

impl<const N: usize> Neg for Scaled<N> {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            model: -self.model,
            ..self
        }
    }
}

impl<const N: usize> Sub for Scaled<N> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

/// Returns an enclosure of 2^`k` `x`.
fn mul_pow2(x: Interval, k: i32) -> Interval {
    const MAX: i32 = 1000;
    let pow2 = |k: i32| i(f64::from(k).exp2());
    if k > 2 * MAX {
        x * interval!(f64::from(MAX).exp2(), f64::INFINITY).unwrap() * pow2(MAX)
    } else if k < -2 * MAX {
        x * interval!(0.0, f64::from(-MAX).exp2()).unwrap() * pow2(-MAX)
    } else {
        x * pow2(k / 2) * pow2(k - k / 2)
    }
}
