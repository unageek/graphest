//! The evaluation of ζ(s, 1) = ζ(s) for large |Im(s)| by the Riemann–Siegel formula, which is
//! implemented in Arb.

use crate::{
    arb_interval_set_ops::{complex_zeta, complex_zeta_derivative},
    interval_set_ops::complex::arithmetic::Complex,
};

/// Returns an enclosure of ζ(`s`), or [`None`] if Arb does not use the formula or takes much time.
pub(super) fn riemann_siegel(s: Complex) -> Option<Complex> {
    // Arb uses the formula if |Im(s)| ≥ 24 p^(3/2) = 12288 and |Re(s)| ≤ 10 + p/10 = 16.4, where
    // p = 64 is the precision. It takes time roughly proportional to √|Im(s)|, which is up to about
    // 0.1 s for |Im(s)| = 2^40.
    let t = s.im.abs();
    if t.inf() < 12288.0 || t.sup() > 1099511627776.0 || s.re.mag() > 16.0 {
        return None;
    }
    let zeta = |s: Complex| {
        let (re, im) = complex_zeta(s.re, s.im);
        Complex::new(re, im)
    };
    let w = zeta(s);
    // Arb uses the Euler–Maclaurin formula for ζ' unless |Im(s)| ≥ 96 p^(3/2), which does not finish
    // in reasonable time if the range of Re(s) is wide.
    let is_point = s.re.is_singleton() && s.im.is_singleton();
    if is_point || s.re.wid() > 0.5 {
        return Some(w);
    }
    // The mean value form.
    let center = s.mid();
    let (re, im) = complex_zeta_derivative(s.re, s.im);
    Some(w.intersection(zeta(center) + Complex::new(re, im) * (s - center)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{number, rect, samples};
    use inari::const_interval;
    use std::time::{Duration, Instant};

    #[test]
    fn riemann_siegel_bounds() {
        for (s, r, max_ratio) in [
            ([0.5, 1e5], 1e-4, 2.5),
            ([0.75, -2e4], 5e-4, 2.5),
            // The mean value form is not tight.
            ([1.5, 1e5], 0.2, 300.0),
        ] {
            let w = riemann_siegel(rect(s, [r; 2])).unwrap();
            let range = samples(s, r)
                .into_iter()
                .map(|s| riemann_siegel(s).unwrap())
                .fold(Complex::EMPTY, Complex::convex_hull);
            for (w, range) in [(w.re, range.re), (w.im, range.im)] {
                assert!(range.subset(w), "{s:?}: {w:?}, {range:?}");
                let ratio = w.wid() / range.wid();
                assert!(ratio < max_ratio, "{s:?}: {ratio}");
            }
        }
    }

    #[test]
    fn riemann_siegel_is_fast() {
        let start = Instant::now();
        let s = Complex::new(
            const_interval!(-0.25, 0.75),
            const_interval!(13000.0, 13000.5),
        );
        assert!(riemann_siegel(s).is_some());
        for (x, y) in [(0.5, 1e4), (0.5, 1e20), (-50.0, 1e10), (17.0, 1e10)] {
            assert!(riemann_siegel(number(x, y)).is_none());
        }
        assert!(start.elapsed() < Duration::from_secs(1));
    }
}
