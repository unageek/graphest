//! The evaluation of ζ(s, a) for s = 0, -1, -2, …, for which it is a polynomial in a.
//!
//! For integers n ≥ 0, ζ(-n, a) = -Bₙ₊₁(a) / (n + 1) (DLMF 25.11.14). By DLMF 24.4.12,
//! it is equal to
//!
//!   -∑ⱼ n! / (n + 1 - 2j)! B₂ⱼ(1/2) / (2j)! xⁿ⁺¹⁻²ʲ,
//!
//! where x = a - 1/2 and j = 0, …, ⌊(n + 1) / 2⌋, since Bₖ(1/2) = 0 for odd k. The cancellation
//! is less severe than that in the sum of powers of a.

use crate::interval_set_ops::complex::{
    arithmetic::Complex, disk::Disk, taylor_model::TaylorModel, zeta::euler_maclaurin::C,
};

/// Returns the model of ζ(s, a), or [`None`] if s is not 0, -1, -2, … or |s| is too large.
/// `s_range` is the range of s.
pub(in crate::interval_set_ops::complex) fn bernoulli(
    s_range: Complex,
    a: TaylorModel<2>,
) -> Option<TaylorModel<2>> {
    const MAX_N: f64 = 2.0 * C.len() as f64;
    let n = -s_range.re.inf();
    if !s_range.is_real_integer() || !(0.0..=MAX_N).contains(&n) {
        return None;
    }
    let x = a - 0.5;
    let x2 = x * x;
    let mut sum = TaylorModel::from(0.0);
    // -n! / m!, where m = n + 1 - 2j.
    let mut factor = Disk::from(-1.0) / (n + 1.0);
    let mut m = n + 1.0;
    // B₂ⱼ(1/2) = (2¹⁻²ʲ - 1) B₂ⱼ (DLMF 24.4.27).
    let mut c = Disk::from(1.0);
    for j in 1.. {
        sum = sum * x2 + factor * c;
        if m < 2.0 {
            break;
        }
        factor = factor * (m * (m - 1.0));
        m -= 2.0;
        c = Disk::rounded(C[j - 1], 0.0, 0.0) * (0.5_f64.powi(2 * j as i32 - 1) - 1.0);
    }
    Some(if m == 0.0 { sum } else { sum * x })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arb_interval_set_ops::complex_hurwitz_zeta_at, interval_set_ops::complex::tests::number,
    };

    #[test]
    fn bernoulli_values() {
        for n in 0..=48 {
            for (a, b) in [(0.625, 0.0), (0.25, 0.5), (-1.5, 8.0)] {
                let s = number(-f64::from(n), 0.0);
                let w = bernoulli(s, TaylorModel::from(Disk::new(a, b, 0.0))).unwrap();
                let w = Complex::from(w.range());
                let (re, im) = complex_hurwitz_zeta_at(-f64::from(n), 0.0, a, b);
                assert!(re.subset(w.re) && im.subset(w.im), "{n}, {a}, {b}: {w:?}");
                assert!(w.re.wid() < 1e-12 * w.abs().sup());
            }
        }
        let a = TaylorModel::from(1.0);
        for s in [number(-49.0, 0.0), number(-1.5, 0.0), number(1.0, 0.0)] {
            assert!(bernoulli(s, a).is_none());
        }
    }
}
