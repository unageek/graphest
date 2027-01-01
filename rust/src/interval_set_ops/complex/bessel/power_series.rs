//! The evaluation of Jₙ(z) and Iₙ(z) by their power series
//! (z/2)ⁿ ∑ₖ yᵏ / (k! Γ(n + k + 1)) for k = 0, 1, …, where y = -z²/4 for J (DLMF 10.2.2)
//! and y = z²/4 for I (DLMF 10.25.2).

use crate::{
    ast::QuaternaryComplexOp,
    interval_set_ops::{
        complex::{
            arithmetic::Complex,
            disk::Disk,
            scaled::Scaled,
            taylor_model::{target_error, TaylorModel},
        },
        i, I_ONE,
    },
};
use inari::Interval;

/// The maximum number of terms.
const MAX_TERMS: u32 = 64;

/// Returns the model of fₙ(z), or [`None`] if the terms do not decrease rapidly or the box is
/// too wide. If Re(z) can be negative and n is not an integer, Im(z) must be nonnegative.
pub(super) fn power_series(
    f: QuaternaryComplexOp,
    n: TaylorModel<2>,
    z: TaylorModel<2>,
) -> Option<Scaled<2>> {
    let (s, l) = sum(f, n, z)?;
    let w = z * 0.5;
    let ln_w = if w.center()[0] < 0.0 {
        // log(w) = log(-w) + i π.
        (-w).ln()? + Disk::from(Complex::I * Interval::PI)
    } else {
        w.ln()?
    };
    Some(Scaled::exp(n * ln_w - l)? * s)
}

/// Returns the models of s and l for which ∑ₖ yᵏ / (k! Γ(n + k + 1)) = s e⁻ˡ, or [`None`]
/// if the terms do not decrease rapidly or the box is too wide.
pub(super) fn sum(
    f: QuaternaryComplexOp,
    n: TaylorModel<2>,
    z: TaylorModel<2>,
) -> Option<(TaylorModel<2>, TaylorModel<2>)> {
    let sign = if f == QuaternaryComplexOp::BesselJ {
        -1.0
    } else {
        1.0
    };
    let y = z * z * (0.25 * sign);
    let abs_y = y.range().abs();
    let [nu, tau] = n.center();
    // If |n| is large, the products below can overflow.
    if abs_y.sup() > (2.0 * (nu + 1.0).hypot(tau)).max(1.0) || nu.hypot(tau) > 1e3 {
        return None;
    }
    let target = target_error(n, z * z.range().mag().recip());
    // Let m = 1, 2, …. `t` is the sum of the terms for k < m multiplied by Γ(n + m),
    // `max` is an approximate maximum of their absolute values, and `power` is yᵐ / m!.
    let mut t = TaylorModel::from(1.0);
    let mut max = 1.0;
    let mut power = y;
    for m in 1..=MAX_TERMS {
        let m = f64::from(m);
        let n_plus_m = n + m;
        let re = Complex::from(n_plus_m.range()).re;
        if re.inf() >= 0.5 {
            // The absolute value of the term for k = m multiplied by Γ(n + m) is
            // |yᵐ / m!| / |n + m|, and the ratios of the absolute values of the successive terms
            // are at most |y| / ((m + 1) (Re(n) + m + 1)).
            let ratio = abs_y / (i(m + 1.0) * (re + I_ONE));
            let rest = power.range().abs() / (i(re.inf()) * (I_ONE - ratio));
            if ratio.sup() < 1.0 && rest.sup() <= target * max {
                let (g, l) = n_plus_m.ln_gamma()?;
                return Some(((t + Disk::disk(rest)) * g.recip()?, l));
            }
        }
        t = t * n_plus_m + power;
        max = (max * n_plus_m.c.mag()).max(power.c.mag());
        power = power * y * Disk::rounded((m + 1.0).recip(), 0.0, 0.0);
    }
    None
}
