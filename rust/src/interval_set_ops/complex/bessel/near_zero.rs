//! Enclosures of the Bessel functions for boxes that can contain z = 0.

use crate::{
    arb_interval_set_ops::{exp, ln, rgamma_over},
    ast::QuaternaryComplexOp,
    interval_set_ops::{
        complex::{
            arithmetic::{add, intersection, mul, power, Complex},
            bessel::{exp_i_pi, power_series::sum},
            disk::Disk,
            scaled::Scaled,
            taylor_model::TaylorModel,
            I_ONE_HALF,
        },
        i, I_ONE, I_TWO, I_ZERO,
    },
};
use inari::{const_interval, Interval};

/// Returns c and d such that Kₙ(z) = c Iₙ(z) + d I₋ₙ(z) or Yₙ(z) = c Jₙ(z) + d J₋ₙ(z),
/// or [`None`] if `n` can be an integer.
fn coefficients(f: QuaternaryComplexOp, n: TaylorModel<2>) -> Option<[Scaled<2>; 2]> {
    let (u, v) = (exp_i_pi(n)?, exp_i_pi(-n)?);
    // 1 / sin(n π) = 2 i / (u - v).
    let csc = (u + v * -Disk::from(1.0)).recip()? * Disk::new(0.0, 2.0, 0.0);
    Some(if f == QuaternaryComplexOp::BesselK {
        // DLMF 10.27.4
        let d = csc * Disk::from(Complex::ONE * Interval::FRAC_PI_2);
        [d * -Disk::from(1.0), d]
    } else {
        // DLMF 10.2.3
        [(u + v) * csc * Disk::from(0.5), csc * -Disk::from(1.0)]
    })
}

/// Does the same as [`near_zero`] for K and Y if n = m is an integer. m must be nonnegative.
fn integer_order(f: QuaternaryComplexOp, m: f64, z: Complex) -> Option<(Complex, Interval)> {
    let w = z * I_ONE_HALF;
    let r = w.abs().sup();
    if r > 0.25 {
        // The bounds of the errors below are not small.
        return None;
    }
    let r = i(r);
    // Let w = z/2, y = w² for K, and y = -w² for Y. By DLMF 10.8.1 and 10.31.1,
    //   fₙ(z) = a (w⁻ᵐ F / 2 ± wᵐ (log(w) S - P / 2)), where the sign is - if m = 0, and
    //   F = ∑ₖ (m - k - 1)! / k! (-y)ᵏ for k = 0, …, m - 1,
    //   S = ∑ₖ yᵏ / (k! (m + k)!) for k = 0, 1, …,
    //   P = ∑ₖ (ψ(k + 1) + ψ(m + k + 1)) yᵏ / (k! (m + k)!) for k = 0, 1, ….
    let a = if f == QuaternaryComplexOp::BesselK {
        I_ONE
    } else {
        -Interval::FRAC_2_PI
    };
    // Let δ = r² exp(r²), where |w| ≤ r. Since ψ(k + 1) ≤ k for k ≥ 1,
    //   |F / (m - 1)! - 1| ≤ δ for m ≥ 1,
    //   |m! S - 1| ≤ δ,
    //   |m! P - (ψ(1) + ψ(m + 1))| ≤ 2 δ.
    let delta = r.sqr() * exp(r.sqr());
    // |wˡ log(w)| ≤ rˡ `ln_w` for l ≥ 1 since xˡ √(log(x)² + π²) increases with x.
    let ln_w = (ln(r).sqr() + Interval::PI.sqr()).sqrt();
    let error = delta * (ln_w + I_ONE);
    if m == 0.0 {
        let ln_w = w.ln();
        let gamma = const_interval!(0.5772156649015328, 0.5772156649015329);
        let v = (Complex::new(ln_w.re + gamma, ln_w.im) + Complex::square(error)) * -a;
        return Some((v, v.abs()));
    }
    // |ψ(1) + ψ(m + 1)| ≤ 2 m for m ≥ 1.
    let rest = exp(i(m) * ln(r)) * rgamma_over(i(m + 1.0)) * (ln_w + i(m) + error);
    let mut c = (Complex::ONE + Complex::square(delta)) * (a / (I_TWO * rgamma_over(i(m))));
    if z.re == I_ZERO || z.im == I_ZERO {
        // F is real.
        c.im = I_ZERO;
    }
    let first = mul_power((c, c.abs()), w, -Complex::ONE * i(m));
    let rest = Complex::square(a.abs() * rest);
    Some(add(first, (rest, rest.abs())))
}

/// Returns enclosures of c wⁿ and |c wⁿ| from those of (c, |c|).
fn mul_power((c, abs): (Complex, Interval), w: Complex, n: Complex) -> (Complex, Interval) {
    let product = mul((c, abs), power(w, -n));
    if c == Complex::ZERO {
        return product;
    }
    // If |wⁿ| is unbounded, the product of the rectangles is the whole plane unless c is real.
    // c wⁿ = σ e^(log(σ c) + n log(w)) for σ = ±1.
    let sign = i(if c.re.sup() < 0.0 { -1.0 } else { 1.0 });
    let v = ((c * sign).ln() + n * w.ln()).exp() * sign;
    intersection(product, (v, v.abs()))
}

/// Returns enclosures of fₙ(z) and |fₙ(z)|, or [`None`] if |z| is not small or the box is too wide.
/// The value at z = 0 is not taken into account. Either Re(z) or Im(z) must be nonnegative on `z`
/// unless n is a real integer and `f` is I or J.
pub(super) fn near_zero(
    f: QuaternaryComplexOp,
    n: Complex,
    z: Complex,
) -> Option<(Complex, Interval)> {
    use QuaternaryComplexOp::*;
    if matches!(f, BesselK | BesselY) && n.is_real_integer() {
        return integer_order(f, n.re.inf(), z);
    }
    let xs = [n, z];
    let [n_model, z_model] = TaylorModel::variables(xs);
    // fₙ(z) is a linear combination of Iₙ(z) and I₋ₙ(z), or Jₙ(z) and J₋ₙ(z).
    let g = match f {
        BesselK => BesselI,
        BesselY => BesselJ,
        _ => f,
    };
    let series = |n: TaylorModel<2>| {
        let (s, l) = sum(g, n, z_model)?;
        Some(Scaled::exp(-l)? * s)
    };
    let term = |w: Scaled<2>, n: Complex| mul_power(w.eval(xs), z * I_ONE_HALF, n);
    if f == g {
        return Some(term(series(n_model)?, n));
    }
    let [c, d] = coefficients(f, n_model)?;
    Some(add(
        term(series(n_model)? * c, n),
        term(series(-n_model)? * d, -n),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::{bessel::bessel, tests::number};
    use QuaternaryComplexOp::*;

    #[test]
    fn bessel_integer_order_near_zero() {
        for (f, n, z) in [
            (BesselK, 0.0, [0.1, 0.1]),
            (BesselK, 0.0, [0.001, 0.0]),
            (BesselK, 1.0, [0.1, 0.0]),
            (BesselY, 0.0, [-0.1, 0.1]),
            (BesselY, 2.0, [0.1, 0.1]),
        ] {
            let (n, z) = (number(n, 0.0), number(z[0], z[1]));
            let (v, abs_v) = near_zero(f, n, z).unwrap();
            let (w, abs_w) = bessel(f, n, z);
            for (x, y) in [(w.re, v.re), (w.im, v.im), (abs_w, abs_v)] {
                assert!(x.subset(y), "{f:?}, {n:?}, {z:?}: {x:?}, {y:?}");
                let error = 0.5 * y.wid() / abs_w.inf();
                assert!(error < 0.05, "{f:?}, {n:?}, {z:?}: {error}");
            }
        }
    }
}
