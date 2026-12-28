use gmp_mpfr_sys::{mpfr, mpfr::rnd_t};
use inari::{interval, Interval};
use rug::{Float, Integer, Rational};

// See `cos_pi`.
pub fn acos_pi(x: Rational) -> Option<Rational> {
    asin_pi(x).map(|y| Rational::from((1, 2)) - y)
}

// See `cos_pi`.
pub fn asin_pi(x: Rational) -> Option<Rational> {
    match 2 * x {
        y if y == -2 => Some((-1, 2).into()),
        y if y == -1 => Some((-1, 6).into()),
        y if y == 0 => Some(0.into()),
        y if y == 1 => Some((1, 6).into()),
        y if y == 2 => Some((1, 2).into()),
        _ => None,
    }
}

pub fn atan_pi(x: Rational) -> Option<Rational> {
    match x {
        x if x == -1 => Some((-1, 4).into()),
        x if x == 0 => Some(0.into()),
        x if x == 1 => Some((1, 4).into()),
        _ => None,
    }
}

// By Niven's theorem, cos(x π) for x ∈ ℚ is rational only if it is 0, ±1/2 or ±1.
pub fn cos_pi(x: Rational) -> Option<Rational> {
    match modulo(6 * x, 12.into()) {
        Some(r) if r == 0 => Some(1.into()),
        Some(r) if r == 2 || r == 10 => Some((1, 2).into()),
        Some(r) if r == 3 || r == 9 => Some(0.into()),
        Some(r) if r == 4 || r == 8 => Some((-1, 2).into()),
        Some(r) if r == 6 => Some((-1).into()),
        _ => None,
    }
}

pub fn div(x: Rational, y: Rational) -> Option<Rational> {
    if y == 0 {
        None
    } else {
        Some(x / y)
    }
}

pub fn gcd(mut x: Rational, y: Rational) -> Option<Rational> {
    let mut y = y.abs();
    while y != 0 {
        let rem = modulo(x, y.clone())?;
        x = y;
        y = rem;
    }
    Some(x.abs())
}

pub fn hypot(x: Rational, y: Rational) -> Option<Rational> {
    let (n, d) = (Rational::from(&x * &x) + Rational::from(&y * &y)).into_numer_denom();
    let (n, n_rem) = n.sqrt_rem(Integer::new());
    let (d, d_rem) = d.sqrt_rem(Integer::new());
    (n_rem == 0 && d_rem == 0).then(|| (n, d).into())
}

pub fn lcm(x: Rational, y: Rational) -> Option<Rational> {
    if x == 0 && y == 0 {
        Some(Rational::new())
    } else {
        let xy = Rational::from(&x * &y);
        div(xy.abs(), gcd(x, y)?)
    }
}

pub fn max(x: Rational, y: Rational) -> Option<Rational> {
    if x < y {
        Some(y)
    } else {
        Some(x)
    }
}

pub fn min(x: Rational, y: Rational) -> Option<Rational> {
    if x < y {
        Some(x)
    } else {
        Some(y)
    }
}

pub fn modulo(x: Rational, y: Rational) -> Option<Rational> {
    if y == 0 {
        None
    } else {
        Some(&x - &y * Rational::from(&x / &y).floor())
    }
}

pub fn modulo_centered(x: Rational, y: Rational) -> Option<Rational> {
    if y == 0 {
        None
    } else {
        let q = (Rational::from(&x / &y) + Rational::from((1, 2))).floor();
        Some(&x - &y * q)
    }
}

pub fn pow(x: Rational, y: Rational) -> Option<Rational> {
    pow_impl(x, y, false)
}

pub fn pow_rational(x: Rational, y: Rational) -> Option<Rational> {
    pow_impl(x, y, true)
}

/// Returns x^y if it is a rational number and one of the following holds; otherwise, [`None`]:
///
/// - y = -1.
/// - The numerators and denominators of x, y, and x^y fit in 32 bits.
///
/// For x < 0 and y ∉ ℤ, the real-valued root of x is taken if `real_roots` is `true`
/// and the denominator of y is odd; otherwise, [`None`] is returned.
fn pow_impl(x: Rational, y: Rational, real_roots: bool) -> Option<Rational> {
    if y == -1 {
        return div(1.into(), x);
    }
    let xn = x.numer().to_i32()?;
    let xd = x.denom().to_u32()?;
    let yn = y.numer().to_i32()?;
    let yd = y.denom().to_u32()?;
    if xn == 0 {
        // 0^y is 0 for y > 0 and undefined otherwise.
        return if yn > 0 { Some(0.into()) } else { None };
    }
    // x^y = (x^(1/yd))^yn.
    let (rn, rd) = if yd == 1 {
        (xn, xd)
    } else {
        if xn < 0 && !(real_roots && yd % 2 == 1) {
            return None;
        }
        let rn = exact_root(xn.unsigned_abs(), yd)? as i32;
        (xn.signum() * rn, exact_root(xd, yd)?)
    };
    let n = yn.unsigned_abs();
    let zn = rn.checked_pow(n)?;
    let zd = rd.checked_pow(n)?;
    if yn >= 0 {
        Some((zn, zd).into())
    } else {
        Some((zd, zn).into())
    }
}

/// Returns the `k`th root of `x` if it is an integer; otherwise, [`None`].
fn exact_root(x: u32, k: u32) -> Option<u32> {
    let (r, rem) = Integer::from(x).root_rem(Integer::new(), k);
    if rem == 0 {
        r.to_u32()
    } else {
        None
    }
}

pub fn re_ln(x: Rational, y: Rational) -> Option<Rational> {
    // ln √(x^2 + y^2) is rational only if x^2 + y^2 = 1.
    (Rational::from(&x * &x) + Rational::from(&y * &y) == 1).then(Rational::new)
}

pub fn re_recip(x: Rational, y: Rational) -> Option<Rational> {
    let d = Rational::from(&x * &x) + Rational::from(&y * &y);
    div(x, d)
}

// See `cos_pi`.
pub fn sin_pi(x: Rational) -> Option<Rational> {
    match modulo(6 * x, 12.into()) {
        Some(r) if r == 0 || r == 6 => Some(0.into()),
        Some(r) if r == 1 || r == 5 => Some((1, 2).into()),
        Some(r) if r == 3 => Some(1.into()),
        Some(r) if r == 7 || r == 11 => Some((-1, 2).into()),
        Some(r) if r == 9 => Some((-1).into()),
        _ => None,
    }
}

pub fn tan_pi(x: Rational) -> Option<Rational> {
    match modulo(4 * x, 4.into()) {
        Some(r) if r == 0 => Some(0.into()),
        Some(r) if r == 1 => Some(1.into()),
        Some(r) if r == 3 => Some((-1).into()),
        _ => None,
    }
}

// Based on `inari::parse::rational_to_f64`.
#[allow(clippy::many_single_char_names)]
pub fn to_interval(r: &Rational) -> Interval {
    let mut f = Float::new(f64::MANTISSA_DIGITS);

    unsafe {
        let orig_emin = mpfr::get_emin();
        let orig_emax = mpfr::get_emax();
        mpfr::set_emin((f64::MIN_EXP - (f64::MANTISSA_DIGITS as i32) + 1).into());
        mpfr::set_emax(f64::MAX_EXP.into());
        let rnd = rnd_t::RNDD;
        let t = mpfr::set_q(f.as_raw_mut(), r.as_raw(), rnd);
        mpfr::subnormalize(f.as_raw_mut(), t, rnd);
        let a = mpfr::get_d(f.as_raw(), rnd);
        let rnd = rnd_t::RNDU;
        let t = mpfr::set_q(f.as_raw_mut(), r.as_raw(), rnd);
        mpfr::subnormalize(f.as_raw_mut(), t, rnd);
        let b = mpfr::get_d(f.as_raw(), rnd);
        mpfr::set_emin(orig_emin);
        mpfr::set_emax(orig_emax);
        interval!(a, b).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! r {
        ($i:literal) => {
            Rational::from($i)
        };

        ($p:literal / $q:literal) => {
            Rational::from(($p, $q))
        };
    }

    macro_rules! test {
        ($f:path, $x:expr, $y:expr) => {
            assert_eq!($f($x), $y);
        };

        ($f:path, $x:expr, $y:expr, $z:expr) => {
            assert_eq!($f($x, $y), $z);
        };

        (@commut $(@$af:ident)* $f:path, $(@$ax:ident)* $x:expr, $(@$ay:ident)* $y:expr, $z:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $z);
            test!($(@$af)* $f, $(@$ax)* $y, $(@$ay)* $x, $z);
        };

        ($(@$af:ident)* $f:path, @even $(@$ax:ident)* $x:expr, $(@$ay:ident)* $y:expr, $z:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $z);
            test!($(@$af)* $f, $(@$ax)* -$x, $(@$ay)* $y, $z);
        };

        ($(@$af:ident)* $f:path, @odd $(@$ax:ident)* $x:expr, $(@$ay:ident)* $y:expr, $z:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $z);
            test!($(@$af)* $f, $(@$ax)* -$x, $(@$ay)* $y, $z.map(|z: Rational| -z));
        };

        ($(@$af:ident)* $f:path, $(@$ax:ident)* $x:expr, @even $(@$ay:ident)* $y:expr, $z:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $z);
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* -$y, $z);
        };

        ($(@$af:ident)* $f:path, $(@$ax:ident)* $x:expr, @odd $(@$ay:ident)* $y:expr, $z:expr) => {
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* $y, $z);
            test!($(@$af)* $f, $(@$ax)* $x, $(@$ay)* -$y, $z.map(|z: Rational| -z));
        };
    }

    #[test]
    fn acos_pi() {
        use super::acos_pi;
        test!(acos_pi, r!(-2), None);
        test!(acos_pi, r!(-1), Some(r!(1)));
        test!(acos_pi, r!(-1 / 2), Some(r!(2 / 3)));
        test!(acos_pi, r!(-1 / 3), None);
        test!(acos_pi, r!(0), Some(r!(1 / 2)));
        test!(acos_pi, r!(1 / 3), None);
        test!(acos_pi, r!(1 / 2), Some(r!(1 / 3)));
        test!(acos_pi, r!(1), Some(r!(0)));
        test!(acos_pi, r!(2), None);
    }

    #[test]
    fn asin_pi() {
        use super::asin_pi;
        test!(asin_pi, r!(-2), None);
        test!(asin_pi, r!(-1), Some(r!(-1 / 2)));
        test!(asin_pi, r!(-1 / 2), Some(r!(-1 / 6)));
        test!(asin_pi, r!(-1 / 3), None);
        test!(asin_pi, r!(0), Some(r!(0)));
        test!(asin_pi, r!(1 / 3), None);
        test!(asin_pi, r!(1 / 2), Some(r!(1 / 6)));
        test!(asin_pi, r!(1), Some(r!(1 / 2)));
        test!(asin_pi, r!(2), None);
    }

    #[test]
    fn atan_pi() {
        use super::atan_pi;
        test!(atan_pi, r!(-2), None);
        test!(atan_pi, r!(-1), Some(r!(-1 / 4)));
        test!(atan_pi, r!(-1 / 2), None);
        test!(atan_pi, r!(0), Some(r!(0)));
        test!(atan_pi, r!(1 / 2), None);
        test!(atan_pi, r!(1), Some(r!(1 / 4)));
        test!(atan_pi, r!(2), None);
    }

    #[test]
    fn cos_pi() {
        use super::cos_pi;
        test!(cos_pi, r!(-1), Some(r!(-1)));
        test!(cos_pi, r!(-1 / 2), Some(r!(0)));
        test!(cos_pi, r!(0), Some(r!(1)));
        test!(cos_pi, r!(1 / 2), Some(r!(0)));
        test!(cos_pi, r!(1), Some(r!(-1)));
        test!(cos_pi, r!(3 / 2), Some(r!(0)));
        test!(cos_pi, r!(2), Some(r!(1)));
        test!(cos_pi, r!(5 / 2), Some(r!(0)));
        test!(cos_pi, r!(3), Some(r!(-1)));
    }

    #[test]
    fn div() {
        use super::div;
        test!(div, r!(0), r!(0), None);
        test!(div, @odd r!(2 / 3), r!(0), None);
        test!(div, @odd r!(2 / 3), @odd r!(4 / 5), Some(r!(5 / 6)));
    }

    #[test]
    fn gcd() {
        use super::gcd;
        test!(gcd, r!(0), r!(0), Some(r!(0)));
        test!(@commut gcd, @even r!(2 / 3), r!(0), Some(r!(2 / 3)));
        test!(@commut gcd, @even r!(2 / 3), @even r!(4 / 5), Some(r!(2 / 15)));
    }

    #[test]
    fn hypot() {
        use super::hypot;
        test!(hypot, r!(0), r!(0), Some(r!(0)));
        test!(@commut hypot, @even r!(2 / 3), r!(0), Some(r!(2 / 3)));
        test!(@commut hypot, @even r!(3 / 5), @even r!(4 / 5), Some(r!(1)));
        test!(@commut hypot, @even r!(1), @even r!(1), None);
    }

    #[test]
    fn lcm() {
        use super::lcm;
        test!(lcm, r!(0), r!(0), Some(r!(0)));
        test!(@commut lcm, @even r!(2 / 3), r!(0), Some(r!(0)));
        test!(@commut lcm, @even r!(2 / 3), @even r!(4 / 5), Some(r!(4)));
    }

    #[test]
    fn max() {
        use super::max;
        test!(@commut max, r!(2 / 3), r!(4 / 5), Some(r!(4 / 5)));
    }

    #[test]
    fn min() {
        use super::min;
        test!(@commut min, r!(2 / 3), r!(4 / 5), Some(r!(2 / 3)));
    }

    #[test]
    fn modulo() {
        use super::modulo;
        test!(modulo, r!(0), r!(0), None);
        test!(modulo, r!(0), r!(4 / 5), Some(r!(0)));
        test!(modulo, r!(0), r!(-4 / 5), Some(r!(0)));
        test!(modulo, r!(2 / 3), r!(0), None);
        test!(modulo, r!(2 / 3), r!(4 / 5), Some(r!(2 / 3)));
        test!(modulo, r!(2 / 3), r!(-4 / 5), Some(r!(-2 / 15)));
        test!(modulo, r!(4 / 5), r!(2 / 3), Some(r!(2 / 15)));
        test!(modulo, r!(4 / 5), r!(-2 / 3), Some(r!(-8 / 15)));
        test!(modulo, r!(-2 / 3), r!(0), None);
        test!(modulo, r!(-2 / 3), r!(4 / 5), Some(r!(2 / 15)));
        test!(modulo, r!(-2 / 3), r!(-4 / 5), Some(r!(-2 / 3)));
        test!(modulo, r!(-4 / 5), r!(2 / 3), Some(r!(8 / 15)));
        test!(modulo, r!(-4 / 5), r!(-2 / 3), Some(r!(-2 / 15)));
    }

    #[test]
    fn modulo_centered() {
        use super::modulo_centered;
        test!(modulo_centered, r!(0), r!(0), None);
        test!(modulo_centered, r!(0), r!(4 / 5), Some(r!(0)));
        test!(modulo_centered, r!(0), r!(-4 / 5), Some(r!(0)));
        test!(modulo_centered, r!(2 / 3), r!(0), None);
        test!(modulo_centered, r!(1 / 3), r!(4 / 5), Some(r!(1 / 3)));
        test!(modulo_centered, r!(2 / 3), r!(4 / 5), Some(r!(-2 / 15)));
        test!(modulo_centered, r!(2 / 3), r!(-4 / 5), Some(r!(-2 / 15)));
        test!(modulo_centered, r!(-2 / 3), r!(4 / 5), Some(r!(2 / 15)));
        test!(modulo_centered, r!(-2 / 3), r!(-4 / 5), Some(r!(2 / 15)));
        test!(modulo_centered, @odd r!(7 / 3), @even r!(4 / 5), Some(r!(-1 / 15)));
        test!(modulo_centered, r!(1 / 2), r!(1), Some(r!(-1 / 2)));
        test!(modulo_centered, r!(-1 / 2), r!(1), Some(r!(-1 / 2)));
        test!(modulo_centered, r!(1 / 2), r!(-1), Some(r!(1 / 2)));
        test!(modulo_centered, r!(-1 / 2), r!(-1), Some(r!(1 / 2)));
    }

    #[test]
    fn pow_rational() {
        use super::pow_rational;
        test!(pow_rational, r!(0), r!(-4), None);
        test!(pow_rational, r!(0), r!(-3), None);
        test!(pow_rational, r!(0), r!(-4 / 5), None);
        test!(pow_rational, r!(0), r!(-3 / 5), None);
        test!(pow_rational, r!(0), r!(0), None);
        test!(pow_rational, r!(0), r!(3 / 5), Some(r!(0)));
        test!(pow_rational, r!(0), r!(4 / 5), Some(r!(0)));
        test!(pow_rational, r!(0), r!(3), Some(r!(0)));
        test!(pow_rational, r!(0), r!(4), Some(r!(0)));
        test!(pow_rational, @even r!(2 / 3), r!(-4), Some(r!(81 / 16)));
        test!(pow_rational, @odd r!(2 / 3), r!(-3), Some(r!(27 / 8)));
        test!(pow_rational, @even r!(2 / 3), r!(-4 / 5), None);
        test!(pow_rational, @odd r!(2 / 3), r!(-3 / 5), None);
        test!(pow_rational, @even r!(2 / 3), r!(0), Some(r!(1)));
        test!(pow_rational, @odd r!(2 / 3), r!(3 / 5), None);
        test!(pow_rational, @even r!(2 / 3), r!(4 / 5), None);
        test!(pow_rational, @odd r!(2 / 3), r!(3), Some(r!(8 / 27)));
        test!(pow_rational, @even r!(2 / 3), r!(4), Some(r!(16 / 81)));

        test!(pow_rational, r!(1), r!(1 / 2), Some(r!(1)));
    }

    #[test]
    fn re_ln() {
        use super::re_ln;
        test!(re_ln, r!(0), r!(0), None);
        test!(@commut re_ln, @even r!(1), r!(0), Some(r!(0)));
        test!(@commut re_ln, @even r!(3 / 5), @even r!(4 / 5), Some(r!(0)));
        test!(@commut re_ln, @even r!(1), @even r!(1), None);
    }

    #[test]
    fn sin_pi() {
        use super::sin_pi;
        test!(sin_pi, r!(-1), Some(r!(0)));
        test!(sin_pi, r!(-1 / 2), Some(r!(-1)));
        test!(sin_pi, r!(0), Some(r!(0)));
        test!(sin_pi, r!(1 / 2), Some(r!(1)));
        test!(sin_pi, r!(1), Some(r!(0)));
        test!(sin_pi, r!(3 / 2), Some(r!(-1)));
        test!(sin_pi, r!(2), Some(r!(0)));
        test!(sin_pi, r!(5 / 2), Some(r!(1)));
        test!(sin_pi, r!(3), Some(r!(0)));
    }

    #[test]
    fn tan_pi() {
        use super::tan_pi;
        test!(tan_pi, r!(-1 / 4), Some(r!(-1)));
        test!(tan_pi, r!(0), Some(r!(0)));
        test!(tan_pi, r!(1 / 4), Some(r!(1)));
        test!(tan_pi, r!(3 / 4), Some(r!(-1)));
        test!(tan_pi, r!(1), Some(r!(0)));
        test!(tan_pi, r!(5 / 4), Some(r!(1)));
    }

    #[test]
    fn cos_sin_pi_halves() {
        use super::{cos_pi, sin_pi};
        test!(cos_pi, r!(1 / 3), Some(r!(1 / 2)));
        test!(cos_pi, r!(-1 / 3), Some(r!(1 / 2)));
        test!(cos_pi, r!(2 / 3), Some(r!(-1 / 2)));
        test!(cos_pi, r!(4 / 3), Some(r!(-1 / 2)));
        test!(cos_pi, r!(5 / 3), Some(r!(1 / 2)));
        test!(cos_pi, r!(7 / 3), Some(r!(1 / 2)));
        test!(cos_pi, r!(1 / 6), None);
        test!(cos_pi, r!(1 / 4), None);
        test!(sin_pi, r!(1 / 6), Some(r!(1 / 2)));
        test!(sin_pi, r!(5 / 6), Some(r!(1 / 2)));
        test!(sin_pi, r!(7 / 6), Some(r!(-1 / 2)));
        test!(sin_pi, r!(11 / 6), Some(r!(-1 / 2)));
        test!(sin_pi, r!(13 / 6), Some(r!(1 / 2)));
        test!(sin_pi, r!(-1 / 6), Some(r!(-1 / 2)));
        test!(sin_pi, r!(1 / 3), None);
        test!(sin_pi, r!(1 / 4), None);
    }

    #[test]
    fn pow_roots() {
        use super::{pow, pow_rational};
        test!(pow, r!(8), r!(1 / 3), Some(r!(2)));
        test!(pow, r!(27 / 8), r!(-2 / 3), Some(r!(4 / 9)));
        test!(pow, r!(16), r!(3 / 4), Some(r!(8)));
        test!(pow, r!(-8), r!(1 / 3), None);
        test!(pow, r!(2), r!(1 / 3), None);
        test!(pow, r!(8 / 3), r!(1 / 3), None);
        test!(pow_rational, @odd r!(8), r!(1 / 3), Some(r!(2)));
        test!(pow_rational, @odd r!(27 / 8), r!(-1 / 3), Some(r!(2 / 3)));
        test!(pow_rational, @even r!(27 / 8), r!(-2 / 3), Some(r!(4 / 9)));
        test!(pow_rational, r!(-16), r!(1 / 4), None);
        test!(pow_rational, r!(-1), r!(1 / 4294967295u32), Some(r!(-1)));
        test!(pow_rational, r!(4294967296u64), r!(1 / 2), None);

        // The reciprocal is not limited to 32 bits.
        test!(pow, r!(0), r!(-1), None);
        test!(pow, r!(4294967296u64), r!(-1), Some(r!(1 / 4294967296u64)));
        test!(pow, r!(4294967296u64), r!(-2), None);

        // No overflow when negating the exponent.
        test!(pow, r!(2), r!(-2147483648), None);
        test!(pow, r!(-1), r!(-2147483648), Some(r!(1)));
        test!(pow_rational, r!(1 / 2), r!(-2147483648), None);
    }
}
