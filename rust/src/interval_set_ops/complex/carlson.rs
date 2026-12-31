//! Carlson's symmetric elliptic integrals (DLMF §19.16(i)) for complex arguments.

use crate::interval_set_ops::{
    complex::{arithmetic::Complex, disk::Disk},
    I_ZERO,
};
use std::{
    f64::consts::PI,
    ops::{Add, Div, Mul, Neg, Sub},
};

/// A disk that contains the values of a function, and disks that contain those of its derivatives
/// with respect to N variables.
#[derive(Clone, Copy)]
pub(super) struct Jet<const N: usize> {
    pub(super) value: Disk,
    pub(super) derivatives: [Disk; N],
}

impl<const N: usize> Jet<N> {
    pub(super) fn new(value: Disk, derivatives: [Disk; N]) -> Self {
        Self { value, derivatives }
    }

    /// Returns f(`self`), given enclosures of f and f' over `self`. The one of f' is not used
    /// if N = 0.
    fn chain(self, f: Disk, df: Disk) -> Self {
        Self::new(f, self.derivatives.map(|d| d * df))
    }

    fn recip(self) -> Option<Self> {
        let r = self.value.recip()?;
        Some(self.chain(r, -r.sqr()))
    }

    fn root(self) -> Option<Self> {
        let r = self.value.root()?;
        Some(self.chain(r, if N > 0 { r.recip()? / 2.0 } else { r }))
    }

    fn sqr(self) -> Self {
        self * self
    }
}

impl<const N: usize> Add for Jet<N> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let mut z = Self::new(self.value + rhs.value, self.derivatives);
        for (d, e) in z.derivatives.iter_mut().zip(rhs.derivatives) {
            *d = *d + e;
        }
        z
    }
}

impl<const N: usize> Div<f64> for Jet<N> {
    type Output = Self;

    /// `rhs` must be positive.
    fn div(self, rhs: f64) -> Self {
        Self::new(self.value / rhs, self.derivatives.map(|d| d / rhs))
    }
}

impl<const N: usize> From<f64> for Jet<N> {
    fn from(x: f64) -> Self {
        Self::new(x.into(), [0.0.into(); N])
    }
}

impl<const N: usize> Mul for Jet<N> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let mut z = Self::new(self.value * rhs.value, self.derivatives);
        for (d, e) in z.derivatives.iter_mut().zip(rhs.derivatives) {
            *d = *d * rhs.value + self.value * e;
        }
        z
    }
}

impl<const N: usize> Mul<f64> for Jet<N> {
    type Output = Self;

    /// `rhs` must be positive.
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.value * rhs, self.derivatives.map(|d| d * rhs))
    }
}

impl<const N: usize> Neg for Jet<N> {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.value, self.derivatives.map(|d| -d))
    }
}

impl<const N: usize> Sub for Jet<N> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

/// Returns enclosures of R_F(x², y², z²) and R_D(x², y², z²) (DLMF §19.16(i)), given
/// `dx` = z² - x² and `dy` = z² - y². The functions are continued analytically
/// from Re(x), Re(y), Re(z) > 0 to the region where none of x + y, x + z, and y + z
/// is in (-∞, 0].
pub(super) fn carlson_fd(
    x: Complex,
    y: Complex,
    z: Complex,
    dx: Complex,
    dy: Complex,
) -> [Complex; 2] {
    const UNKNOWN: [Complex; 2] = [Complex::ENTIRE; 2];
    let is_real = [x, y, z].iter().all(|w| w.im == I_ZERO);
    let [mut x, mut y, mut z, mut dx, mut dy] = [x, y, z, dx, dy].map(Disk::from);
    let mut sum = Disk::from(0.0);
    // 4⁻ⁿ, where n is the number of steps done.
    let mut c = 1.0;
    for _ in 0..32 {
        let [x2, y2, z2] = [x, y, z].map(Disk::sqr);
        let xy2 = x2 + y2;
        // The means of the squares with the weights 1/3, 1/3, 1/3 and 1/5, 1/5, 3/5.
        let [a, b] = [(xy2 + z2) / 3.0, (xy2 + z2 * 3.0) / 5.0];
        // See `carlson_j` for the second condition.
        if [dx, dy]
            .iter()
            .all(|d| [a, b].iter().all(|a| 128.0 * d.mag() <= a.mig()))
            && [x, y].iter().all(|w| w.dot(z) > 0.0)
        {
            let [Some(a), Some(b), Some(x_recip)] = [a, b, x].map(Disk::recip) else {
                return UNKNOWN;
            };
            // The absolute values of the variables of the polynomials are at most 1/128.
            // The N-th terms of the series are bounded by (1/2)_N / N! and (3/2)_N / N! times
            // 128⁻ᴺ (DLMF 19.19.1, 19.19.7), so the remainders are at most 128⁻⁸ and 4 · 128⁻⁸.
            let remainder = |c: f64| Disk::new(0.0, 0.0, c * 2.0_f64.powi(-56));
            let one = Disk::from(1.0);

            // DLMF 19.36.1
            let [x1, y1, z1] = [dx * 2.0 - dy, dy * 2.0 - dx, -(dx + dy)].map(|d| d * a / 3.0);
            let xy = x1 * y1;
            let e2 = xy - z1.sqr();
            let e3 = xy * z1;
            let e22 = e2.sqr();
            let f = one - e2 / 10.0 + e3 / 14.0 + e22 / 24.0
                - e2 * e3 * 3.0 / 44.0
                - e22 * e2 * 5.0 / 208.0
                + e3.sqr() * 3.0 / 104.0
                + e22 * e3 / 16.0
                + remainder(1.0);
            // 1/√a = √(1 - x1) / x.
            let Some(sqrt) = (one - x1).sqrt() else {
                return UNKNOWN;
            };
            let f = f * sqrt * x_recip;

            // DLMF 19.36.2
            let [x1, y1, z1] = [dx * 4.0 - dy, dy * 4.0 - dx, -(dx + dy)].map(|d| d * b / 5.0);
            let (xy, z2) = (x1 * y1, z1.sqr());
            let e2 = xy - z2 * 6.0;
            let e3 = (xy * 3.0 - z2 * 8.0) * z1;
            let e4 = (xy - z2) * z2 * 3.0;
            let e5 = xy * z2 * z1;
            let es = [e2, e3, e4, e5].map(|e| Jet::new(e, []));
            let d = carlson_j_polynomial(es).value + remainder(4.0);
            let Some(sqrt) = (one - x1).sqrt() else {
                return UNKNOWN;
            };
            let d = sum + d * b * sqrt * x_recip * c;
            return [f, d].map(|w| {
                let w = Complex::from(w);
                if is_real {
                    Complex::new(w.re, I_ZERO)
                } else {
                    w
                }
            });
        }

        let (xz, yz) = (x + z, y + z);
        let [Some(p), Some(q), Some(r)] = [x + y, xz, yz].map(Disk::sqrt) else {
            return UNKNOWN;
        };
        // DLMF 19.26.20, where λ = x y + x z + y z and thus z² + λ = (x + z) (y + z).
        let term = (z * xz * yz).recip().unwrap_or(Disk::ENTIRE);
        sum = sum + term * (3.0 * c);
        // DLMF 19.26.18, where (x² + λ) / 4 = (x + y) (x + z) / 4, and so on.
        [x, y, z] = [p * q, p * r, q * r].map(|w| w / 2.0);
        [dx, dy] = [dx / 4.0, dy / 4.0];
        c /= 4.0;
    }
    UNKNOWN
}

/// Returns an enclosure of R_J(x², y², z², p²) (DLMF §19.16(i)), given the differences
/// p² - x², p² - y², and p² - z², or [`None`] if the enclosure is unbounded.
///
/// The centers of x, y, z, and p must be in the closed right half-plane up to rounding; otherwise,
/// [`None`] is returned. The function is continued analytically from them to the disks.
pub(super) fn carlson_j<const N: usize>(
    [mut x, mut y, mut z, mut p]: [Jet<N>; 4],
    [px, py, pz]: [Jet<N>; 3],
) -> Option<Jet<N>> {
    /// An upper bound of the error of a calculated value of arg(w).
    const ARG_ERROR: f64 = 1e-12;

    if [x, y, z, p]
        .iter()
        .any(|w| w.value.arg().abs() > PI / 2.0 + ARG_ERROR)
    {
        return None;
    }

    let one = Jet::from(1.0);
    let mut delta = px * py * pz;
    // 8⁻ⁿ √((p² - x²) (p² - y²) (p² - z²)) for the initial values of the variables,
    // where n is the number of steps done.
    let mut root = delta.root();
    // a - x², a - y², a - z², and a - p² for the mean a = (x² + y² + z² + 2 p²)/5.
    let dp = -(px + py + pz) / 5.0;
    let mut ds = [dp + px, dp + py, dp + pz, dp];
    let mut sum = Jet::from(0.0);
    // 4⁻ⁿ.
    let mut c = 1.0;
    for _ in 0..32 {
        let p2 = p.sqr();
        let a = (x.sqr() + y.sqr() + z.sqr() + p2 * 2.0) / 5.0;
        // The series holds where x, y, z, and p are close to each other. It is not enough that
        // their squares are, since p, for example, can be close to -x near the imaginary axis.
        if ds.iter().all(|d| 128.0 * d.value.mag() <= a.value.mig())
            && [x, y, z].iter().all(|w| w.value.dot(p.value) > 0.0)
        {
            // The absolute values of the variables of the polynomial are at most 1/128.
            // As in `carlson_fd`, the remainder of the series is at most 4 · 128⁻⁸. It is at most
            // 4 · 64⁻⁸ where they are at most 1/64, so by Cauchy's estimate, its derivative
            // with respect to each of them is at most 128 times the latter.
            let a_recip = a.recip()?;
            let [x1, y1, z1, p1] = ds.map(|d| d * a_recip);
            let mut remainder = Jet::from(0.0);
            remainder.value = Disk::new(0.0, 0.0, 4.0 * 2.0_f64.powi(-56));
            for (i, r) in remainder.derivatives.iter_mut().enumerate() {
                let slope = Disk::new(0.0, 0.0, 512.0 * 2.0_f64.powi(-48));
                *r = [x1, y1, z1, p1]
                    .iter()
                    .fold(*r, |r, w| r + w.derivatives[i] * slope);
            }

            // DLMF 19.36.2
            let xyz = x1 * y1 * z1;
            let p12 = p1.sqr();
            let e2 = x1 * y1 + (x1 + y1) * z1 - p12 * 3.0;
            let e3 = xyz + (e2 + p12 * 2.0) * p1 * 2.0;
            let e4 = (xyz * 2.0 + (e2 + p12 * 3.0) * p1) * p1;
            let e5 = xyz * p12;
            let j = carlson_j_polynomial([e2, e3, e4, e5]) + remainder;
            // 1/√a = √(1 - p1) / p.
            return Some(sum + j * a_recip * (one - p1).root()? * p.recip()? * c);
        }

        let (xy, xz, yz) = (x + y, x + z, y + z);
        let q = p2 + x * yz + y * z;
        let factors = [p + x, p + y, p + z];
        let d_recip = (factors[0] * factors[1] * factors[2]).recip()?;
        let e = delta * d_recip.sqr();

        // For positive x, y, z, and p (DLMF 19.26.22, 19.26.23, 19.26.26, 19.2.18),
        //     R_J(x², y², z², p²) = R_J(x'², y'², z'², p'²) / 4 + 6 g(e) / d,
        // where x' = √(x + y) √(x + z) / 2, and similarly for y' and z', p' = √q / 2,
        // q = p² + x y + x z + y z, d = (p + x) (p + y) (p + z), e = (p - x) (p - y) (p - z) / d,
        // and g(e) = tan⁻¹(√e) / √e.
        //
        // Let D be the set of the points (x, y, z, p) such that Re(x), Re(y), Re(z), Re(p) > 0 and
        // q ∉ (-∞, 0], and let S = arg(p) + arg(q) - arg(p + x) - arg(p + y) - arg(p + z).
        // The formula holds on D if g(e) is replaced with h(e) = (tan⁻¹(√e) - π) / √e
        // where |S| > π.
        //
        // Proof. D is connected: a point of D stays in D if p is replaced with √(p² + t) for t ≥ 0,
        // since neither p² + t nor q + t is in (-∞, 0]; then, if t is large enough, x, y, and z
        // can be moved to positive numbers, and p to a positive number, within D.
        // Both R_J are analytic on D, since Re(x'), Re(y'), Re(z'), Re(p') > 0. So it is enough
        // to show that G is analytic on D, where G = g(e) if |S| ≤ π and G = h(e) if |S| > π.
        //
        // Since 1 + e = 2 p q / d ≠ 0, S is a continuous branch of arg(1 + e) on D. In addition,
        // |S| < π/2 + π + 3 π/2 = 3 π, and S = 0 for positive x, y, z, and p.
        //   - If |S| < π, then e ∉ (-∞, -1], so g is analytic at e.
        //   - If |S| = π, then e < -1. Let t be the limit of √e from the side where |S| < π. That
        //     from the other side is -t. Since tan⁻¹(w) = π/2 - tan⁻¹(1/w) for Re(w) > 0, both g(e)
        //     and h(e) tend to (π/2 - tan⁻¹(1/t)) / t from the respective sides. So G is continuous
        //     and hence analytic there.
        //   - If |S| > π, then e ∉ (-∞, -1], since otherwise |S| would be 3 π. By the lemma below,
        //     e ∉ (-1, 0]. So h is analytic at e.
        //
        // Lemma. If Re(x), Re(y), Re(z), Re(p) > 0 and e ∈ (-1, 0], then q ∉ (-∞, 0] and S = 0.
        //
        // Suppose that q = -a for a ≥ 0. Let -b = p (x + y + z) + x y z / p. Then d = -(a + b) p
        // and e = (a - b) / (a + b), so e ∈ (-1, 0] implies b ≥ a > 0. The rational function
        //     (s + x) (s + y) (s + z) / (s² - p²)
        //         = s + x + y + z - ((a + b) / 2) / (s - p) + ((b - a) / 2) / (s + p)
        // of s has a positive real part on the imaginary axis, and also where Re(s) ≥ 0 and |s| is
        // large. By the argument principle, it has as many zeros as poles in the right half-plane.
        // However, p is its only pole there, while its zeros -x, -y, and -z are not there.
        //
        // Next, let w(x) = (p - x) / (p + x), so that e = w(x) w(y) w(z). Since -p, the pole of w,
        // is in the left half-plane, w maps the right half-plane onto a disk, which contains
        // w(p) = 0. So x, y, and z can be moved within the right half-plane so that w(x), w(y), and
        // w(z) are multiplied by a number that decreases from 1 to 0. Meanwhile, e ∈ (-1, 0], so S
        // is continuous by the first part, and is a multiple of 2 π, since 1 + e > 0.
        // Finally, x = y = z = p, where S = arg(p) + arg(4 p²) - 3 arg(2 p) = 0. ∎
        //
        // By continuity, the formula also holds on the boundary of D if arg(q) = ±π is chosen
        // according to the side from which q approaches (-∞, 0). Since R_J(x², y², z², p²)
        // is continuous there, either side can be chosen.
        let mut arg =
            p.value.arg() + q.value.arg() - factors.iter().map(|w| w.value.arg()).sum::<f64>();
        let mut q_root = q.root()?;
        if arg.abs() > PI && q.value.arg().abs() > PI - ARG_ERROR {
            // Choose the side where |S| < π, since p' + x', for example, can be close to 0
            // on the other side.
            arg -= (2.0 * PI).copysign(arg);
            q_root = -q_root;
        }
        sum = sum + carlson_j_term(e, d_recip, root, arg)? * (6.0 * c);

        let [r, s, t] = [xy.root()?, xz.root()?, yz.root()?];
        [x, y, z] = [r * s, r * t, s * t].map(|w| w / 2.0);
        p = q_root / 2.0;
        // The differences of the squares of the variables are divided by 4.
        ds = ds.map(|d| d / 4.0);
        delta = delta / 64.0;
        root = root.map(|r| r / 8.0);
        c /= 4.0;
    }
    None
}

/// Returns an enclosure of the polynomial in DLMF 19.36.2, given E₂, E₃, E₄, and E₅.
fn carlson_j_polynomial<const N: usize>([e2, e3, e4, e5]: [Jet<N>; 4]) -> Jet<N> {
    let e22 = e2.sqr();
    Jet::from(1.0) - e2 * 3.0 / 14.0 + e3 / 6.0 + e22 * 9.0 / 88.0
        - e4 * 3.0 / 22.0
        - e2 * e3 * 9.0 / 52.0
        + e5 * 3.0 / 26.0
        - e22 * e2 / 16.0
        + e3.sqr() * 3.0 / 40.0
        + e2 * e4 * 3.0 / 20.0
        + e22 * e3 * 45.0 / 272.0
        - (e3 * e4 + e2 * e5) * 9.0 / 68.0
}

/// Returns an enclosure of tan⁻¹(√e)/(√e d), or (tan⁻¹(√e) - π)/(√e d) if |`arg`| > π,
/// given e, 1/d, √e d, and `arg` ≡ arg(1 + e) (mod 2 π), where |`arg`| < 3 π and Re(√e) ≥ 0.
/// The sign of `root` = √e d is ignored.
fn carlson_j_term<const N: usize>(
    e: Jet<N>,
    d_recip: Jet<N>,
    root: Option<Jet<N>>,
    arg: f64,
) -> Option<Jet<N>> {
    let mag = e.value.mag();
    let mag0 = e.value.center().mag();
    if mag0 < 0.125 && mag < 0.5 && arg.abs() < PI {
        // tan⁻¹(√e)/√e = Σ (-e)ᵏ/(2k + 1).
        let sum = |coef: fn(f64) -> f64, e: Disk, n: i32| {
            (0..n).rev().fold(Disk::from(0.0), |s, k| {
                let c = coef(k as f64);
                s * -e + Disk::new(c, 0.0, f64::EPSILON * c)
            })
        };
        // The number of terms n such that |e|ⁿ ≲ 10⁻¹⁶ for |e| ≤ 1/8.
        let terms = |mag: f64| {
            if mag < 1e-17 {
                1
            } else {
                ((-37.0 / mag.ln()) as i32 + 1).min(18)
            }
        };
        let n = terms(mag0);
        let center = sum(|k| 1.0 / (2.0 * k + 1.0), e.value.center(), n);
        // The absolute value of the derivative is at most (1/3)/(1 - |e|)².
        let slope = 0.4 / (1.0 - mag).powi(2);
        let f = center + Disk::new(0.0, 0.0, 1.2 * mag0.powi(n) + slope * e.value.rad());
        let df = if N > 0 {
            let n = terms(mag);
            -sum(|k| (k + 1.0) / (2.0 * k + 3.0), e.value, n) + Disk::new(0.0, 0.0, mag.powi(n))
        } else {
            f
        };
        return Some(e.chain(f, df) * d_recip);
    }

    // The function is (tan⁻¹(t) + k π)/(t d) for t = √e and k ∈ {0, -1}. It is evaluated without e,
    // whose enclosure is wide if d is close to 0.
    let mut root = root?;
    let mut t = root * d_recip;
    // Choose the sign of t such that Re(t) = Im(i t) ≥ 0, where -0 is considered to be negative
    // as it is by `arg`.
    if t.value.mul_i().arg().is_sign_negative() {
        (root, t) = (-root, -t);
    }
    let one = Disk::from(1.0);
    let it = t.value.mul_i();
    // arg(1 + e) = arg(1 + i t) + arg(1 - i t) where |arg(1 + e)| < π. Comparing this with `arg` is
    // reliable even if |arg(1 + e)| ≈ π, where the sign of Im(t) can be wrong due to rounding.
    // If Re(t) = 0, the imaginary part of `-(it - one)` is -0, whereas that of `one - it` is 0.
    let turns = ((arg - (one + it).arg() - (-(it - one)).arg()) / (2.0 * PI)).round();
    let k = if turns == 0.0 { 0.0 } else { -1.0 };
    let half_turns = |k: f64| Disk::new(k * PI, 0.0, k.abs() * f64::EPSILON);
    let f = if t.value.center().mag() <= 1.0 {
        t.value.atan()? + half_turns(k)
    } else {
        half_turns(k + 0.5) - t.value.recip()?.atan()?
    };
    let df = if N > 0 {
        (one + t.value.sqr()).recip()?
    } else {
        f
    };
    Some(t.chain(f, df) * root.recip()?)
}
