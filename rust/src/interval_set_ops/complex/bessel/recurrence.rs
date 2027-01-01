//! The Taylor coefficients of the Bessel functions in z, obtained by recurrence relations.

use crate::{
    arb::Acb, arb_interval_set_ops::complex_bessel_at, ast::QuaternaryComplexOp,
    interval_set_ops::complex::disk::Disk,
};

/// Returns fₙ(z₀) and fₙ₊₁(z₀).
pub(in crate::interval_set_ops::complex) fn initial_values(
    f: QuaternaryComplexOp,
    n: &Acb,
    z0: [f64; 2],
) -> [Acb; 2] {
    let next = n.mul_add(1.0, [1.0, 0.0]);
    [n, &next].map(|n| complex_bessel_at(f, n, z0))
}

/// Returns bₖ for k < `terms`, where fₙ(z₀ + h t) = ∑ₖ bₖ tᵏ, or [`None`] if z₀ is too close to 0.
/// `values` are those given by [`initial_values`].
pub(in crate::interval_set_ops::complex) fn taylor_coefficients(
    f: QuaternaryComplexOp,
    n: Disk,
    z0: Disk,
    h: f64,
    values: [Disk; 2],
    terms: usize,
) -> Option<Vec<Disk>> {
    use QuaternaryComplexOp::*;
    // fₙ'(z) = (n / z) fₙ(z) ± fₙ₊₁(z) (DLMF 10.6.2, 10.29.2).
    let q = z0.recip()? * h;
    let [v0, v1] = values;
    let v1 = v1 * h;
    let b1 = n * q * v0 + if f == BesselI { v1 } else { -v1 };
    let mut b = vec![v0, b1];
    // By Bessel's equation z² f'' + z f' + (σ z² - n²) f = 0 (DLMF 10.2.1, 10.25.1),
    // (k + 1) (k + 2) bₖ₊₂ = -((k + 1) (2k + 1) q bₖ₊₁ + ((k² - n²) q² + σ h²) bₖ
    //                         + 2 σ h² q bₖ₋₁ + σ h² q² bₖ₋₂), where q = h / z₀.
    let h2 = Disk::from(h)
        * h
        * if matches!(f, BesselJ | BesselY) {
            1.0
        } else {
            -1.0
        };
    let (q2, n2) = (q.sqr(), n.sqr());
    let (c1, c2) = (h2 * q * 2.0, h2 * q2);
    for k in 2..terms {
        let j = (k - 2) as f64;
        let mut sum = q * b[k - 1] * ((j + 1.0) * (2.0 * j + 1.0))
            + ((Disk::from(j * j) - n2) * q2 + h2) * b[k - 2];
        if k >= 3 {
            sum = sum + c1 * b[k - 3];
        }
        if k >= 4 {
            sum = sum + c2 * b[k - 4];
        }
        b.push(-sum / ((j + 1.0) * (j + 2.0)));
    }
    b.truncate(terms);
    Some(b)
}
