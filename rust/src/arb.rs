use graphest_flint_sys::*;
use inari::{interval, Interval};
use std::{mem::MaybeUninit, ops::Drop};

// Notes:
//
// - We always need to pass Arb pointers as `*_ptr` to Arb functions even if they expect `*_srcptr`,
//   due to: https://github.com/rust-lang/rust-bindgen/issues/1962
//
// - Arb is thread-safe, thus we implement `Send` and `Sync` for Arb types.
//   https://arblib.org/issues.html#thread-safety-and-caches

/// Constants that correspond to the values of `arf_rnd_t`.
#[derive(Clone, Copy, Debug)]
enum ArfRound {
    // Down = 0,
    // Up = 1,
    Floor = 2,
    Ceil = 3,
    // Near = 4,
}

/// A wrapper for the `arf_t` type.
struct Arf(arf_struct);

impl Arf {
    /// Creates an `Arf` value initialized to be zero.
    pub fn new() -> Self {
        unsafe {
            let mut x = MaybeUninit::uninit();
            arf_init(x.as_mut_ptr());
            Self(x.assume_init())
        }
    }

    /// Returns an unsafe mutable pointer to the underlying `arf_t`.
    pub fn as_mut_ptr(&mut self) -> arf_ptr {
        &mut self.0
    }

    /// Returns an unsafe pointer to the underlying `arf_t`.
    pub fn as_ptr(&self) -> arf_srcptr {
        &self.0
    }

    /// Rounds `self` to a [`f64`] number using the given rounding mode.
    pub fn to_f64_round(&self, round: ArfRound) -> f64 {
        unsafe { arf_get_d(self.as_ptr() as arf_ptr, round as arf_rnd_t) }
    }
}

impl Drop for Arf {
    fn drop(&mut self) {
        unsafe {
            arf_clear(self.as_mut_ptr());
        }
    }
}

unsafe impl Send for Arf {}
unsafe impl Sync for Arf {}

/// A wrapper for the `arb_t` type.
pub struct Arb(arb_struct);

impl Arb {
    /// Creates an `Arb` interval initialized to be `[0 ± 0]`.
    pub fn new() -> Self {
        unsafe {
            let mut x = MaybeUninit::uninit();
            arb_init(x.as_mut_ptr());
            Self(x.assume_init())
        }
    }

    /// Returns an unsafe mutable pointer to the underlying `arb_t`.
    pub fn as_mut_ptr(&mut self) -> arb_ptr {
        &mut self.0
    }

    /// Returns an unsafe pointer to the underlying `arb_t`.
    pub fn as_ptr(&self) -> arb_srcptr {
        &self.0
    }

    /// Creates an `Arb` interval that encloses `x`.
    pub fn from_interval(x: Interval) -> Self {
        let mut y = Self::new();
        if x.is_singleton() {
            unsafe {
                arb_set_d(y.as_mut_ptr(), x.inf());
            }
        } else if !x.is_common_interval() {
            unsafe {
                arb_zero_pm_inf(y.as_mut_ptr());
            }
        } else {
            // The midpoint of nearby endpoints needs up to 54 bits to be exact,
            // and 64 bits cost no more, since they fit in one limb.
            let mut a = Arf::new();
            let mut b = Arf::new();
            unsafe {
                arf_set_d(a.as_mut_ptr(), x.inf());
                arf_set_d(b.as_mut_ptr(), x.sup());
                arb_set_interval_arf(y.as_mut_ptr(), a.as_ptr(), b.as_ptr(), 64);
            }
        }
        y
    }

    /// Returns the lower bound of the interval.
    ///
    /// This is faster than `self.to_interval().sup()` if you don't need the upper bound.
    pub fn inf(&self) -> f64 {
        let mut x = Arf::new();
        unsafe {
            arb_get_lbound_arf(
                x.as_mut_ptr(),
                self.as_ptr() as arb_ptr,
                f64::MANTISSA_DIGITS.into(),
            );
        }
        let x = x.to_f64_round(ArfRound::Floor);
        if x.is_nan() {
            f64::NEG_INFINITY
        } else {
            x
        }
    }

    /// Returns the upper bound of the interval.
    ///
    /// This is faster than `self.to_interval().sup()` if you don't need the lower bound.
    pub fn sup(&self) -> f64 {
        let mut x = Arf::new();
        unsafe {
            arb_get_ubound_arf(
                x.as_mut_ptr(),
                self.as_ptr() as arb_ptr,
                f64::MANTISSA_DIGITS.into(),
            );
        }
        let x = x.to_f64_round(ArfRound::Ceil);
        if x.is_nan() {
            f64::INFINITY
        } else {
            x
        }
    }

    /// Returns an [`Interval`] that encloses `self`.
    pub fn to_interval(&self) -> Interval {
        let mut a = Arf::new();
        let mut b = Arf::new();
        unsafe {
            arb_get_interval_arf(
                a.as_mut_ptr(),
                b.as_mut_ptr(),
                self.as_ptr() as arb_ptr,
                f64::MANTISSA_DIGITS.into(),
            );
        }
        interval!(
            a.to_f64_round(ArfRound::Floor),
            b.to_f64_round(ArfRound::Ceil)
        )
        .unwrap_or(Interval::ENTIRE) // [+∞ ± c], [-∞ ± c] or [NaN ± c]
    }
}

impl Drop for Arb {
    fn drop(&mut self) {
        unsafe {
            arb_clear(self.as_mut_ptr());
        }
    }
}

unsafe impl Send for Arb {}
unsafe impl Sync for Arb {}

/// A wrapper for the `acb_t` type.
#[repr(transparent)]
pub struct Acb(acb_struct);

impl Acb {
    /// Creates an `Acb` interval initialized to be `[0 ± 0] + [0 ± 0]i`.
    pub fn new() -> Self {
        unsafe {
            let mut x = MaybeUninit::uninit();
            acb_init(x.as_mut_ptr());
            Self(x.assume_init())
        }
    }

    /// Creates an `Acb` interval from the real and imaginary parts.
    pub fn from_parts(mut re: Arb, mut im: Arb) -> Self {
        let mut z = Acb::new();
        unsafe {
            acb_set_arb_arb(z.as_mut_ptr(), re.as_mut_ptr(), im.as_mut_ptr());
        }
        z
    }

    /// Returns an unsafe mutable pointer to the underlying `acb_t`.
    pub fn as_mut_ptr(&mut self) -> acb_ptr {
        &mut self.0
    }

    /// Returns an unsafe pointer to the underlying `acb_t`.
    pub fn as_ptr(&self) -> acb_srcptr {
        &self.0
    }

    /// Returns the real part of `self`.
    pub fn real(&self) -> Arb {
        let mut x = Arb::new();
        unsafe {
            acb_get_real(x.as_mut_ptr(), self.as_ptr() as acb_ptr);
        }
        x
    }

    /// Returns the imaginary part of `self`.
    pub fn imag(&self) -> Arb {
        let mut x = Arb::new();
        unsafe {
            acb_get_imag(x.as_mut_ptr(), self.as_ptr() as acb_ptr);
        }
        x
    }
}

impl Drop for Acb {
    fn drop(&mut self) {
        unsafe {
            acb_clear(self.as_mut_ptr());
        }
    }
}

impl From<Arb> for Acb {
    fn from(mut x: Arb) -> Self {
        let mut z = Acb::new();
        unsafe {
            acb_set_arb(z.as_mut_ptr(), x.as_mut_ptr());
        }
        z
    }
}

unsafe impl Send for Acb {}
unsafe impl Sync for Acb {}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::{const_interval, Interval};

    #[test]
    fn inclusion_property() {
        let xs = [
            Interval::EMPTY,
            const_interval!(0.0, 0.0),
            const_interval!(1.0, 1.0),
            Interval::PI,
            const_interval!(0.0, f64::INFINITY),
            const_interval!(f64::NEG_INFINITY, 0.0),
            Interval::ENTIRE,
            // The case where rounding up the interval radius (`mag_t`) produces a carry:
            // As opposed to `f64`, the hidden bit is not used in the mantissa of a `mag_t`.
            //         a =  0.0₂
            //         b =  0.111...111 1₂ × 2^1
            //                ^^^^^^^^^^^ 31 1's (1-bit larger than what can fit in the mantissa)
            // (b - a)/2 =  0.111...111 1₂ × 2^0
            //       rad =  1.000...00₂    × 2^0  <- Round the mantissa of (b - a)/2 up to
            //           =  0.100...000₂   × 2^1     the nearest 30-bit number. (produces a carry)
            //                ^^^^^^^^^ the mantissa of a `mag_t` (30-bit)
            const_interval!(0.0, 1.9999999990686774),
            // The case where the width exceeds `f64::MAX`.
            const_interval!(-1.7976931348623157e308, 1.7976931348623157e308),
            // The case where the midpoint is inexact.
            const_interval!(1e-300, 1e300),
        ];
        for x in xs {
            let x_arb = Arb::from_interval(x);
            let a = x_arb.inf();
            let b = x_arb.sup();
            let y = x_arb.to_interval();
            assert_eq!(a, y.inf());
            assert_eq!(b, y.sup());
            assert!(x.subset(y));
        }
    }

    #[test]
    fn tightness() {
        // The balls do not contain the numbers adjacent to the intervals,
        // which they would if the midpoints were rounded to `f64`.
        let xs = [
            Interval::PI,
            const_interval!(1.0, 1.0000000000000002),
            const_interval!(-5e-324, 1e-320),
        ];
        for x in xs {
            let x_arb = Arb::from_interval(x);
            for y in [x.inf().next_down(), x.sup().next_up()] {
                let mut y_arf = Arf::new();
                unsafe {
                    arf_set_d(y_arf.as_mut_ptr(), y);
                    assert_eq!(
                        arb_contains_arf(x_arb.as_ptr() as arb_ptr, y_arf.as_ptr()),
                        0
                    );
                }
            }
        }
    }
}
