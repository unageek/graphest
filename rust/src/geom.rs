use crate::region::Region;
use inari::{interval, Interval};
use std::{array::from_fn, cell::Cell};

/// A one-dimensional geometric region that represents a line segment.
///
/// Conceptually, it is a pair of two [`Interval`]s `inner` and `outer`
/// that satisfy `inner ⊆ outer`. `inner` can be empty, while `outer` cannot.
#[derive(Clone, Debug)]
pub struct Box1D {
    l: Interval,
    r: Interval,
}

impl Box1D {
    /// Creates a new [`Box1D`] with the given bounds.
    pub fn new(l: Interval, r: Interval) -> Self {
        assert!(l.inf() <= r.sup());
        Self { l, r }
    }

    /// Returns the inner region.
    pub fn inner(&self) -> Interval {
        let l = self.l.sup();
        let r = self.r.inf();
        if l <= r {
            interval!(l, r).unwrap()
        } else {
            Interval::EMPTY
        }
    }

    /// Returns the left bound of the region.
    pub fn left(&self) -> Interval {
        self.l
    }

    /// Returns the outer region.
    pub fn outer(&self) -> Interval {
        interval!(self.l.inf(), self.r.sup()).unwrap()
    }

    /// Returns the right bound of the region.
    pub fn right(&self) -> Interval {
        self.r
    }
}

/// A two-dimensional geometric region that represents an axis-aligned rectangle.
///
/// Conceptually, it is a pair of two [`Region`]s `inner` and `outer`
/// that satisfy `inner ⊆ outer`. `inner` can be empty, while `outer` cannot.
#[derive(Clone, Debug)]
pub struct Box2D(Box1D, Box1D);

impl Box2D {
    /// Creates a new [`Box2D`] with the given bounds.
    pub fn new(l: Interval, r: Interval, b: Interval, t: Interval) -> Self {
        Self(Box1D::new(l, r), Box1D::new(b, t))
    }

    /// Returns the bottom bound of the region.
    pub fn bottom(&self) -> Interval {
        self.1.left()
    }

    /// Returns the inner region.
    pub fn inner(&self) -> Region {
        Region::new(self.0.inner(), self.1.inner())
    }

    /// Returns the left bound of the region.
    pub fn left(&self) -> Interval {
        self.0.left()
    }

    /// Returns the outer region.
    pub fn outer(&self) -> Region {
        Region::new(self.0.outer(), self.1.outer())
    }

    /// Returns the right bound of the region.
    pub fn right(&self) -> Interval {
        self.0.right()
    }

    /// Returns the top bound of the region.
    pub fn top(&self) -> Interval {
        self.1.right()
    }

    /// Swaps the axes of the region.
    pub fn transpose(&self) -> Self {
        Self(self.1.clone(), self.0.clone())
    }
}

/// The type of the formula that should be used for performing geometric transformations.
#[derive(Clone, Copy, Debug)]
pub enum TransformationMode {
    /// Suitable for transformation from image coordinates to real coordinates,
    /// which usually involves exact divisions (division by image dimensions).
    Fast,
    /// Suitable for transformation from real coordinates to image coordinates,
    /// which usually involves inexact divisions (division by lengths of the plot range).
    Precise,
}

/// A one-dimensional affine transformation that consists of scaling and translation.
#[derive(Clone, Debug)]
pub enum Transformation1D {
    Fast {
        s: Interval,
        t: Interval,
    },
    Precise {
        a0: Interval,
        a01: Interval,
        x0: Interval,
        x01: Interval,
    },
}

impl Transformation1D {
    /// Creates a transformation that maps each source point to the corresponding destination point.
    pub fn new(
        from_points: [Interval; 2],
        to_points: [Interval; 2],
        mode: TransformationMode,
    ) -> Self {
        let [a0, a1] = from_points;
        let [x0, x1] = to_points;
        match mode {
            TransformationMode::Fast => Self::Fast {
                s: (x1 - x0) / (a1 - a0),
                t: (-a0).mul_add((x1 - x0) / (a1 - a0), x0),
            },
            TransformationMode::Precise => Self::Precise {
                a0,
                a01: a1 - a0,
                x0,
                x01: x1 - x0,
            },
        }
    }

    /// Returns the inverse transformation.
    ///
    /// The result is exact for [`TransformationMode::Precise`], but is not for [`TransformationMode::Fast`],
    /// whose scale and translation are rounded once more.
    pub fn inverse(&self) -> Self {
        match *self {
            Self::Fast { s, t } => Self::Fast {
                s: s.recip(),
                t: -t / s,
            },
            Self::Precise { a0, a01, x0, x01 } => Self::Precise {
                a0: x0,
                a01: x01,
                x0: a0,
                x01: a01,
            },
        }
    }
}

/// The number of entries in the cache of a [`CachedTransformation1D`], must be a power of two.
const CACHE_SIZE: usize = 64;

/// A cached version of [`Transformation1D`] that holds the images of recently transformed points,
/// since the same points tend to be transformed repeatedly.
#[derive(Clone, Debug)]
pub struct CachedTransformation1D {
    t: Transformation1D,
    // The images of recently transformed points, indexed by their hashes.
    cache: [Cell<(f64, Interval)>; CACHE_SIZE],
}

impl CachedTransformation1D {
    pub fn new(t: Transformation1D) -> Self {
        Self {
            t,
            cache: from_fn(|_| Cell::new((f64::NAN, Interval::EMPTY))),
        }
    }
}

impl From<Transformation1D> for CachedTransformation1D {
    fn from(t: Transformation1D) -> Self {
        Self::new(t)
    }
}

/// A tensor product of two one-dimensional affine transformations of type `T`.
///
/// `T` can be either [`Transformation1D`] or [`CachedTransformation1D`].
#[derive(Clone, Debug)]
pub struct Transformation2D<T = Transformation1D>(T, T);

impl<T: From<Transformation1D>> Transformation2D<T> {
    /// Creates a transformation that maps each source point to the corresponding destination point.
    pub fn new(from_points: [Region; 2], to_points: [Region; 2], mode: TransformationMode) -> Self {
        Self(
            Transformation1D::new(
                [from_points[0].x(), from_points[1].x()],
                [to_points[0].x(), to_points[1].x()],
                mode,
            )
            .into(),
            Transformation1D::new(
                [from_points[0].y(), from_points[1].y()],
                [to_points[0].y(), to_points[1].y()],
                mode,
            )
            .into(),
        )
    }
}

pub trait Transform<T> {
    /// Returns an enclosure of the geometric object transformed by `t`.
    fn transform(&self, t: &T) -> Self;
}

impl<T> Transform<T> for Box1D
where
    Interval: Transform<T>,
{
    fn transform(&self, t: &T) -> Self {
        Self {
            l: self.l.transform(t),
            r: self.r.transform(t),
        }
    }
}

impl<T> Transform<Transformation2D<T>> for Box2D
where
    Interval: Transform<T>,
{
    fn transform(&self, t: &Transformation2D<T>) -> Self {
        Self(self.0.transform(&t.0), self.1.transform(&t.1))
    }
}

impl Transform<Transformation1D> for Interval {
    fn transform(&self, t: &Transformation1D) -> Self {
        match *t {
            Transformation1D::Fast { s, t } => self.mul_add(s, t),
            Transformation1D::Precise { a0, a01, x0, x01 } => ((*self - a0) / a01).mul_add(x01, x0),
        }
    }
}

impl Transform<CachedTransformation1D> for Interval {
    fn transform(&self, c: &CachedTransformation1D) -> Self {
        if !self.is_singleton() {
            return self.transform(&c.t);
        }
        let x = self.inf();
        let i = x.to_bits().wrapping_mul(0x9e3779b97f4a7c15)
            >> (u64::BITS - CACHE_SIZE.trailing_zeros());
        let slot = &c.cache[i as usize];
        let (x0, y0) = slot.get();
        if x0 == x {
            return y0;
        }
        let y = self.transform(&c.t);
        slot.set((x, y));
        y
    }
}

pub trait TransformInPlace<T> {
    /// The in-place version of [`Transform`].
    fn transform_in_place(&mut self, t: &T);
}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::const_interval;

    #[test]
    fn box2d() {
        let u = Box2D::new(
            const_interval!(0.33, 0.34),
            const_interval!(0.66, 0.67),
            const_interval!(1.33, 1.34),
            const_interval!(1.66, 1.67),
        );

        assert_eq!(
            u.inner(),
            Region::new(const_interval!(0.34, 0.66), const_interval!(1.34, 1.66))
        );

        assert_eq!(
            u.outer(),
            Region::new(const_interval!(0.33, 0.67), const_interval!(1.33, 1.67))
        );

        let u = Box2D::new(
            const_interval!(0.33, 0.66),
            const_interval!(0.34, 0.67),
            const_interval!(1.33, 1.66),
            const_interval!(1.34, 1.67),
        );

        assert_eq!(u.inner(), Region::EMPTY);

        assert_eq!(
            u.outer(),
            Region::new(const_interval!(0.33, 0.67), const_interval!(1.33, 1.67))
        );
    }
}
