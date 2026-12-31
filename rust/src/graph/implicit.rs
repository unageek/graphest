use crate::{
    block::{Block, BlockQueue, Coordinate, IntegerParameter, RealParameter},
    eval_cache::{EvalCacheLevel, EvalImplicitCache},
    eval_result::EvalArgs,
    geom::{Box2D, CachedTransformation1D, Transform, Transformation2D, TransformationMode},
    graph::{
        common::{
            point_interval, simple_fraction, subdivide_m, subdivide_n, subdivide_n_theta,
            subdivide_t_implicit, subpixel_outer, PixelState, QueuedBlockIndex,
        },
        Graph, GraphingError, GraphingErrorKind, GraphingStatistics, Padding,
    },
    image::{Image, PixelIndex, PixelRange},
    interval_set::{DecSignSet, SignSet},
    region::Region,
    relation::{Relation, RelationType, VarIndices},
    set_arg,
    traits::BytesAllocated,
    vars,
    vars::VarSet,
    Ternary,
};
use inari::{const_interval, interval, Decoration, Interval};
use std::time::{Duration, Instant};

const XY: VarSet = vars!(VarSet::X | VarSet::Y);

/// The graphing algorithm for implicit relations.
pub struct Implicit {
    rel: Relation,
    var_indices: VarIndices,
    subdivision_dirs: Vec<VarSet>,
    im: Image<PixelState>,
    // Queue blocks that will be subdivided instead of the divided blocks to save memory.
    bs_to_subdivide: BlockQueue,
    // Affine transformation from image coordinates to real coordinates.
    im_to_real: Transformation2D<CachedTransformation1D>,
    stats: GraphingStatistics,
    mem_limit: usize,
    cache_eval_on_region: EvalImplicitCache,
    cache_eval_on_point: EvalImplicitCache,
}

impl Implicit {
    pub fn new(
        rel: Relation,
        region: Box2D,
        im_width: u32,
        im_height: u32,
        padding: Padding,
        mem_limit: usize,
    ) -> Self {
        assert_eq!(rel.relation_type(), RelationType::Implicit);

        let vars = rel.vars();
        let var_indices = rel.var_indices().clone();
        let mut subdivision_dirs = if vars.contains(VarSet::X) || vars.contains(VarSet::Y) {
            vec![XY]
        } else {
            vec![]
        };
        subdivision_dirs.extend(
            [VarSet::M, VarSet::N, VarSet::N_THETA, VarSet::T]
                .into_iter()
                .filter(|&d| vars.contains(d)),
        );

        let mut g = Self {
            rel,
            var_indices,
            subdivision_dirs,
            im: Image::new(im_width, im_height),
            bs_to_subdivide: BlockQueue::new(XY | vars),
            im_to_real: Transformation2D::new(
                [
                    Region::new(
                        point_interval(padding.left as f64),
                        point_interval(padding.bottom as f64),
                    ),
                    Region::new(
                        point_interval((im_width - padding.right) as f64),
                        point_interval((im_height - padding.top) as f64),
                    ),
                ],
                [
                    Region::new(region.left(), region.bottom()),
                    Region::new(region.right(), region.top()),
                ],
                TransformationMode::Fast,
            ),
            stats: GraphingStatistics {
                eval_count: 0,
                pixels: im_width as usize * im_height as usize,
                pixels_complete: 0,
                time_elapsed: Duration::ZERO,
            },
            mem_limit,
            cache_eval_on_region: EvalImplicitCache::new(EvalCacheLevel::Univariate, vars),
            cache_eval_on_point: if XY.contains(vars) {
                EvalImplicitCache::new(EvalCacheLevel::Full, vars)
            } else {
                EvalImplicitCache::new(EvalCacheLevel::Univariate, vars)
            },
        };

        // The midpoints obtained by bisecting the range of t are tested as single points.
        // They are more likely to satisfy equations exactly if their significands are short.
        let t_range = widen_for_bisection(g.rel.t_range());

        let k = (im_width.max(im_height) as f64).log2().ceil() as i8;
        let mut bs = vec![Block {
            m: IntegerParameter::new(g.rel.m_range()),
            n: IntegerParameter::new(g.rel.n_range()),
            n_theta: IntegerParameter::new(g.rel.n_theta_range()),
            t: RealParameter::new(t_range),
            x: Coordinate::new(0, k),
            y: Coordinate::new(0, k),
            ..Default::default()
        }];

        if vars.contains(VarSet::M) {
            bs = bs
                .into_iter()
                .flat_map(|b| b.m.subdivide0().into_iter().map(move |m| Block { m, ..b }))
                .collect::<Vec<_>>();
        }

        if vars.contains(VarSet::N) {
            bs = bs
                .into_iter()
                .flat_map(|b| b.n.subdivide0().into_iter().map(move |n| Block { n, ..b }))
                .collect::<Vec<_>>();
        }

        if vars.contains(VarSet::N_THETA) {
            bs = bs
                .into_iter()
                .flat_map(|b| {
                    b.n_theta
                        .subdivide0()
                        .into_iter()
                        .map(move |n_theta| Block { n_theta, ..b })
                })
                .collect::<Vec<_>>();
        }

        if vars.contains(VarSet::T) {
            bs = bs
                .into_iter()
                .flat_map(|b| b.t.subdivide0().into_iter().map(move |t| Block { t, ..b }))
                .collect::<Vec<_>>();
        }

        let last_block = bs.len() - 1;
        g.set_last_queued_block(&bs[last_block], last_block, None)
            .unwrap();

        for mut b in bs {
            b.next_dir_index = (0..g.subdivision_dirs.len())
                .find(|&i| Self::is_subdivisible(&b, g.subdivision_dirs[i]))
                .unwrap_or(g.subdivision_dirs.len()) as u8;
            g.bs_to_subdivide.push_back(b);
        }

        g
    }

    fn refine_impl(&mut self, duration: Duration, now: &Instant) -> Result<bool, GraphingError> {
        let mut sub_bs = vec![];
        let mut incomplete_sub_bs = vec![];
        let mut args = self.rel.create_args();
        while let Some(b) = self.bs_to_subdivide.pop_front() {
            let bi = self.bs_to_subdivide.begin_index() - 1;
            let next_dir = if (b.next_dir_index as usize) < self.subdivision_dirs.len() {
                Some(self.subdivision_dirs[b.next_dir_index as usize])
            } else {
                None
            };
            match next_dir {
                Some(XY) => self.subdivide_xy(&mut sub_bs, &b),
                Some(VarSet::M) => subdivide_m(&mut sub_bs, &b),
                Some(VarSet::N) => subdivide_n(&mut sub_bs, &b),
                Some(VarSet::N_THETA) => subdivide_n_theta(&mut sub_bs, &b),
                Some(VarSet::T) => subdivide_t_implicit(&mut sub_bs, &b),
                Some(_) => panic!(),
                _ => sub_bs.push(b.clone()),
            }

            for sub_b in sub_bs.drain(..) {
                let complete = if sub_b.x.is_superpixel() {
                    self.process_block(&sub_b, &mut args)
                } else {
                    self.process_subpixel_block(&sub_b, &mut args)
                };
                if !complete {
                    incomplete_sub_bs.push(sub_b);
                }
            }

            let n_max = match next_dir {
                Some(XY) => 1,
                Some(VarSet::M | VarSet::N | VarSet::N_THETA) => 2,
                Some(VarSet::T) => 2,
                Some(_) => panic!(),
                _ => 0,
            };

            let it = (0..self.subdivision_dirs.len())
                .cycle()
                .skip(
                    if incomplete_sub_bs.len() <= n_max {
                        // Subdivide in the same direction again.
                        b.next_dir_index
                    } else {
                        // Subdivide in other direction.
                        b.next_dir_index + 1
                    }
                    .into(),
                )
                .take(self.subdivision_dirs.len());

            for mut sub_b in incomplete_sub_bs.drain(..) {
                let next_dir_index = next_dir.and_then(|_| {
                    it.clone()
                        .find(|&i| Self::is_subdivisible(&sub_b, self.subdivision_dirs[i]))
                });

                if let Some(i) = next_dir_index {
                    sub_b.next_dir_index = i as u8;
                } else {
                    // Cannot subdivide in any direction.
                    for p in &self.pixels_in_image(&b) {
                        self.im[p] = PixelState::Uncertain(None);
                    }
                    continue;
                }

                self.bs_to_subdivide.push_back(sub_b.clone());
                let last_bi = self.bs_to_subdivide.end_index() - 1;
                self.set_last_queued_block(&sub_b, last_bi, Some(bi))?;
            }

            let mut clear_cache_and_retry = true;
            while self.bytes_allocated() > self.mem_limit {
                if clear_cache_and_retry {
                    self.cache_eval_on_region.clear();
                    self.cache_eval_on_point.clear();
                    clear_cache_and_retry = false;
                } else {
                    return Err(GraphingError {
                        kind: GraphingErrorKind::ReachedMemLimit,
                    });
                }
            }

            if now.elapsed() > duration {
                break;
            }
        }

        if self.bs_to_subdivide.is_empty() {
            if self
                .im
                .pixels()
                .any(|&s| s.is_uncertain_and_undisprovable())
            {
                Err(GraphingError {
                    kind: GraphingErrorKind::ReachedSubdivisionLimit,
                })
            } else {
                Ok(true)
            }
        } else {
            Ok(false)
        }
    }

    /// Tries to prove or disprove the existence of a solution in the block
    /// and returns `true` if it is successful.
    ///
    /// Precondition: the block is a superpixel.
    fn process_block(&mut self, b: &Block, args: &mut EvalArgs) -> bool {
        let pixels = self.pixels_in_image(b);
        if pixels.iter().all(|p| self.im[p] == PixelState::True) {
            // All pixels have already been proven to be true.
            return true;
        }

        let u_up = self.region_clipped(b.x, b.y).outer();
        set_arg!(args, self.var_indices.m, b.m.interval());
        set_arg!(args, self.var_indices.n, b.n.interval());
        set_arg!(args, self.var_indices.n_theta, b.n_theta.interval());
        set_arg!(args, self.var_indices.t, b.t.interval());
        set_arg!(args, self.var_indices.x, u_up.x());
        set_arg!(args, self.var_indices.y, u_up.y());
        let r_u_up = self.rel.eval_implicit(args, &mut self.cache_eval_on_region);

        let result = r_u_up.result(self.rel.forms());

        if result.certainly_true() {
            for p in pixels.iter() {
                self.im[p] = PixelState::True;
            }
            return true;
        }

        result.certainly_false()
    }

    /// Tries to prove or disprove the existence of a solution in the block
    /// and returns `true` if it is successful.
    ///
    /// Precondition: the block is either a pixel or a subpixel.
    fn process_subpixel_block(&mut self, b: &Block, args: &mut EvalArgs) -> bool {
        let pixels = self.pixels_in_image(b);
        if pixels.iter().all(|p| self.im[p] == PixelState::True) {
            // This pixel has already been proven to be true.
            return true;
        }

        let u_up = subpixel_outer(&self.region(b.x, b.y), b);
        let p_dn = self.region(b.x.pixel(), b.y.pixel()).inner();
        let inter = u_up.intersection(&p_dn);

        set_arg!(args, self.var_indices.m, b.m.interval());
        set_arg!(args, self.var_indices.n, b.n.interval());
        set_arg!(args, self.var_indices.n_theta, b.n_theta.interval());
        set_arg!(args, self.var_indices.t, b.t.interval());
        set_arg!(args, self.var_indices.x, u_up.x());
        set_arg!(args, self.var_indices.y, u_up.y());
        let (locally_zero_mask, dac_mask, mut neg_mask, mut pos_mask) = {
            let r_u_up = self.rel.eval_implicit(args, &mut self.cache_eval_on_region);

            let result_mask = r_u_up.result_mask();
            let result = result_mask.eval(self.rel.forms());

            if result.certainly_true() && !inter.is_empty() {
                // The relation is true everywhere in the subpixel, and the subpixel certainly overlaps
                // with the pixel. Therefore, the pixel contains a solution.
                for p in &pixels {
                    self.im[p] = PixelState::True;
                }
                return true;
            }

            if result.certainly_false() {
                // The relation is false everywhere in the subpixel.
                return true;
            }

            if inter.is_empty() {
                // We still need to refine the subpixel to show absence of solutions.
                return false;
            }

            let dac_mask = r_u_up.map(|DecSignSet(_, d)| d >= Decoration::Dac);
            let neg_mask = r_u_up.map(|_| false);
            let pos_mask = neg_mask.clone();

            (result_mask, dac_mask, neg_mask, pos_mask)
        };

        // Evaluate the relation for some sample points within the inner bounds of the subpixel
        // and try proving existence of a solution in two ways:
        //
        // a. Test if the relation is true for any of the sample points.
        //    This is useful especially for plotting inequalities such as "lcm(x, y) ≤ 1".
        //
        // b. Use the intermediate value theorem.
        //    A note on `locally_zero_mask` (for plotting conjunction):
        //    Suppose we are plotting "y = sin(x) && x ≥ 0".
        //    If the conjunct "x ≥ 0" is true throughout the subpixel
        //    and "y - sin(x)" evaluates to `POS` for a sample point and `NEG` for another,
        //    we can conclude that there is a point within the subpixel where the entire relation holds.
        //    Such observation would not be possible by merely converting the relation to
        //    "|y - sin(x)| + |x ≥ 0 ? 0 : 1| = 0".
        let points = {
            let x = inter.x();
            let y = inter.y();
            [
                // Test the corners first as their results can be cached already.
                (x.inf(), y.inf()), // bottom left
                (x.sup(), y.inf()), // bottom right
                (x.inf(), y.sup()), // top left
                (x.sup(), y.sup()), // top right
                (simple_fraction(x), simple_fraction(y)),
            ]
        };

        for point in &points {
            set_arg!(args, self.var_indices.x, point_interval(point.0));
            set_arg!(args, self.var_indices.y, point_interval(point.1));
            let r = self.rel.eval_implicit(args, &mut self.cache_eval_on_point);

            // `ss` is nonempty if the decoration is ≥ `Def`, which will be ensured
            // by taking bitand with `dac_mask`.
            neg_mask |= r.map(|DecSignSet(ss, _)| (SignSet::NEG | SignSet::ZERO).contains(ss));
            pos_mask |= r.map(|DecSignSet(ss, _)| (SignSet::POS | SignSet::ZERO).contains(ss));

            let point_result = r.result(self.rel.forms());

            if point_result.certainly_true()
                || (&(&neg_mask & &pos_mask) & &dac_mask)
                    .solution_certainly_exists(self.rel.forms(), &locally_zero_mask)
            {
                // Found a solution.
                for p in &pixels {
                    self.im[p] = PixelState::True;
                }
                return true;
            }
        }

        false
    }

    /// Returns `true` if the block can be subdivided in the direction `d`.
    fn is_subdivisible(b: &Block, d: VarSet) -> bool {
        d == XY && b.x.is_subdivisible()
            || d == VarSet::M && b.m.is_subdivisible()
            || d == VarSet::N && b.n.is_subdivisible()
            || d == VarSet::N_THETA && b.n_theta.is_subdivisible()
            || d == VarSet::T && b.t.is_subdivisible()
    }

    /// Returns the pixels that are contained in both the block and the image.
    fn pixels_in_image(&self, b: &Block) -> PixelRange {
        let begin = PixelIndex::new(b.x.pixel_index(), b.y.pixel_index());
        let end = if b.x.is_superpixel() {
            PixelIndex::new(
                (begin.x + b.x.width()).min(self.im.width()),
                (begin.y + b.y.width()).min(self.im.height()),
            )
        } else {
            PixelIndex::new(
                (begin.x + 1).min(self.im.width()),
                (begin.y + 1).min(self.im.height()),
            )
        };
        PixelRange::new(
            PixelIndex::new(begin.x, self.im.height() - end.y),
            PixelIndex::new(end.x, self.im.height() - begin.y),
        )
    }

    /// Returns the region that corresponds to the given subpixel.
    fn region(&self, x: Coordinate, y: Coordinate) -> Box2D {
        let pw = x.widthf();
        let ph = y.widthf();
        let px = x.index() as f64 * pw;
        let py = y.index() as f64 * ph;
        Box2D::new(
            point_interval(px),
            point_interval(px + pw),
            point_interval(py),
            point_interval(py + ph),
        )
        .transform(&self.im_to_real)
    }

    /// Returns the region that corresponds to the given pixel or superpixel.
    fn region_clipped(&self, x: Coordinate, y: Coordinate) -> Box2D {
        let pw = x.widthf();
        let ph = y.widthf();
        let px = x.index() as f64 * pw;
        let py = y.index() as f64 * ph;
        Box2D::new(
            point_interval(px),
            point_interval((px + pw).min(self.im.width() as f64)),
            point_interval(py),
            point_interval((py + ph).min(self.im.height() as f64)),
        )
        .transform(&self.im_to_real)
    }

    fn set_last_queued_block(
        &mut self,
        b: &Block,
        block_index: usize,
        parent_block_index: Option<usize>,
    ) -> Result<(), GraphingError> {
        if let Ok(block_index) = QueuedBlockIndex::try_from(block_index) {
            for p in self.pixels_in_image(b).iter() {
                if parent_block_index.is_none()
                    || self.im[p].is_uncertain_and_disprovable(parent_block_index.unwrap())
                {
                    self.im[p] = PixelState::Uncertain(Some(block_index));
                }
            }
            Ok(())
        } else {
            Err(GraphingError {
                kind: GraphingErrorKind::BlockIndexOverflow,
            })
        }
    }

    /// Subdivides both `b.x` and `b.y` and appends the sub-blocks to `sub_bs`.
    /// Four sub-blocks are created at most.
    ///
    /// Precondition: both `b.x.is_subdivisible()` and `b.y.is_subdivisible()` are `true`.
    fn subdivide_xy(&self, sub_bs: &mut Vec<Block>, b: &Block) {
        let [x0, x1] = b.x.subdivide();
        let [y0, y1] = b.y.subdivide();
        if b.x.is_superpixel() {
            let push_x1 = x1.pixel_index() < self.im.width();
            let push_y1 = y1.pixel_index() < self.im.height();
            sub_bs.push(Block { x: x0, y: y0, ..*b });
            if push_x1 {
                sub_bs.push(Block { x: x1, y: y0, ..*b });
            }
            if push_y1 {
                sub_bs.push(Block { x: x0, y: y1, ..*b });
            }
            if push_x1 && push_y1 {
                sub_bs.push(Block { x: x1, y: y1, ..*b });
            }
        } else {
            sub_bs.extend([
                Block { x: x0, y: y0, ..*b },
                Block { x: x1, y: y0, ..*b },
                Block { x: x0, y: y1, ..*b },
                Block { x: x1, y: y1, ..*b },
            ]);
        }
    }
}

impl Graph for Implicit {
    fn get_image(&self, im: &mut Image<Ternary>) {
        assert!(im.width() == self.im.width() && im.height() == self.im.height());
        for (s, dst) in self.im.pixels().copied().zip(im.pixels_mut()) {
            *dst = match s {
                PixelState::True => Ternary::True,
                _ if s.is_uncertain(self.bs_to_subdivide.begin_index()) => Ternary::Uncertain,
                _ => Ternary::False,
            }
        }
    }

    fn get_statistics(&self) -> GraphingStatistics {
        GraphingStatistics {
            eval_count: self.rel.eval_count(),
            pixels_complete: self
                .im
                .pixels()
                .filter(|s| !s.is_uncertain(self.bs_to_subdivide.begin_index()))
                .count(),
            ..self.stats
        }
    }

    fn refine(&mut self, duration: Duration) -> Result<bool, GraphingError> {
        let now = Instant::now();
        let result = self.refine_impl(duration, &now);
        self.stats.time_elapsed += now.elapsed();
        result
    }
}

impl BytesAllocated for Implicit {
    fn bytes_allocated(&self) -> usize {
        self.im.bytes_allocated()
            + self.bs_to_subdivide.bytes_allocated()
            + self.cache_eval_on_region.bytes_allocated()
            + self.cache_eval_on_point.bytes_allocated()
    }
}

/// Returns an interval that contains `x`, chosen so that the midpoints obtained by bisecting it
/// have short significands.
///
/// If `x` is bounded, the width of the interval is an integer power of 2.
/// The only exceptions are single points and intervals too wide for that, which are returned as is.
///
/// If `x` is unbounded, the interval is [0, ∞], [-∞, 0], or [-∞, ∞].
/// Blocks are split at 0, ±1, ±2, ±4, … until they are bounded.
fn widen_for_bisection(x: Interval) -> Interval {
    if x.is_singleton() {
        x
    } else if x.is_common_interval() {
        let min_exp = x.wid().log2().ceil() as i32;
        (min_exp..=f64::MAX_EXP)
            .find_map(|n| {
                let w = f64::from(n).exp2();
                let r = 0.5 * w;
                let a = r * (x.inf() / r).floor();
                interval!(a, a + w).ok().filter(|y| x.subset(*y))
            })
            .unwrap_or(x)
    } else if x.inf() >= 0.0 {
        const_interval!(0.0, f64::INFINITY)
    } else if x.sup() <= 0.0 {
        const_interval!(f64::NEG_INFINITY, 0.0)
    } else {
        Interval::ENTIRE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_widen_for_bisection() {
        fn test(x: Interval, expected: Interval) {
            assert_eq!(widen_for_bisection(x), expected);
        }

        test(const_interval!(0.1, 0.1), const_interval!(0.1, 0.1));
        test(const_interval!(3.0, 5.5), const_interval!(2.0, 6.0));
        test(const_interval!(4.0, 8.0), const_interval!(4.0, 8.0));
        test(const_interval!(-2.3, 5.7), const_interval!(-8.0, 8.0));
        test(
            const_interval!(0.1, f64::INFINITY),
            const_interval!(0.0, f64::INFINITY),
        );
        test(
            const_interval!(f64::NEG_INFINITY, -0.1),
            const_interval!(f64::NEG_INFINITY, 0.0),
        );
        test(const_interval!(-0.1, f64::INFINITY), Interval::ENTIRE);
        test(
            const_interval!(f64::MIN, f64::MAX),
            const_interval!(f64::MIN, f64::MAX),
        );
    }
}
