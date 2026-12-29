// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Metric selection and Lp distance helpers shared by the continuous estimators.
//!
//! The fast paths (`p = 1`, `2`, `3`, `∞`) map onto specialized kiddo metrics,
//! while arbitrary finite `p >= 1` uses the runtime KD-tree. All helpers operate
//! on *powered* distances (`Σ |Δx|^p`), mirroring kiddo's
//! `SquaredEuclidean`/`Minkowski` conventions: ordering and radius comparisons
//! stay in powered space and only the final k-th distance is rooted.
//!
//! [`MinkowskiP`] is an opaque validated value: its inner representation is
//! private, so every constructible instance satisfies `p >= 1` (finite or
//! `+inf`) and `+inf` is always normalized to [`MinkowskiP::INF`].

use core::fmt;

/// Internal representation of a validated [`MinkowskiP`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum MinkowskiPKind {
    One,
    Two,
    Three,
    Inf,
    General(f64),
}

/// A validated Minkowski power parameter $p \in [1, \infty]$.
///
/// Construct instances with [`MinkowskiP::new`], [`MinkowskiP::try_new`],
/// [`MinkowskiP::validate`], or the associated constants [`MinkowskiP::ONE`],
/// [`MinkowskiP::TWO`], [`MinkowskiP::THREE`], [`MinkowskiP::INF`]. Exact common
/// values are classified so estimator hot paths can dispatch to specialized
/// KD-tree metrics; `+inf` is canonicalized to [`MinkowskiP::INF`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinkowskiP(MinkowskiPKind);

/// Error returned when a Minkowski exponent is not in $[1, \infty]$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InvalidMinkowskiP(pub f64);

impl fmt::Display for InvalidMinkowskiP {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Minkowski p must be finite and >= 1, or +inf, but got {}",
            self.0
        )
    }
}

impl std::error::Error for InvalidMinkowskiP {}

impl MinkowskiP {
    /// $p = 1$: Manhattan / taxicab metric.
    pub const ONE: Self = Self(MinkowskiPKind::One);

    /// $p = 2$: Euclidean metric (internally squared).
    pub const TWO: Self = Self(MinkowskiPKind::Two);

    /// $p = 3$: cubic Minkowski metric (internally cubed).
    pub const THREE: Self = Self(MinkowskiPKind::Three);

    /// $p = \infty$: Chebyshev / maximum metric.
    pub const INF: Self = Self(MinkowskiPKind::Inf);

    /// Whether `p` is a valid Minkowski power (`p >= 1`, finite or `+inf`).
    #[inline]
    pub fn is_valid(p: f64) -> bool {
        // True for finite p >= 1 and +inf; false for NaN, negative values and
        // -inf (all comparisons with NaN are false).
        p >= 1.0
    }

    /// Validate and classify a Minkowski power, returning an error for invalid
    /// values (`NaN`, `p < 1`, or `-inf`).
    ///
    /// `+inf` is classified as [`Self::INF`], and exact `1`, `2`, `3` select
    /// their specialized constants; every other valid finite value is kept as
    /// the general runtime path.
    pub fn try_new(p: f64) -> Result<Self, InvalidMinkowskiP> {
        if !Self::is_valid(p) {
            return Err(InvalidMinkowskiP(p));
        }
        Ok(if p == 1.0 {
            Self::ONE
        } else if p == 2.0 {
            Self::TWO
        } else if p == 3.0 {
            Self::THREE
        } else if p.is_infinite() {
            Self::INF
        } else {
            Self(MinkowskiPKind::General(p))
        })
    }

    /// Alias for [`Self::try_new`] emphasizing validation.
    pub fn validate(p: f64) -> Result<Self, InvalidMinkowskiP> {
        Self::try_new(p)
    }

    /// Validate and classify a Minkowski power.
    ///
    /// # Panics
    /// Panics if `p` is `NaN`, below `1`, or negative infinity.
    pub fn new(p: f64) -> Self {
        Self::try_new(p).unwrap_or_else(|err| panic!("{err}"))
    }

    /// Map the legacy Chebyshev flag to a metric (`true = inf`, `false = 2`).
    #[inline]
    pub fn from_chebyshev(use_chebyshev: bool) -> Self {
        if use_chebyshev { Self::INF } else { Self::TWO }
    }

    /// Internal dispatch view of the validated metric.
    #[inline]
    pub(crate) fn kind(self) -> MinkowskiPKind {
        self.0
    }

    /// Defensively revalidate and canonicalize this metric.
    ///
    /// Public constructors already guarantee the invariant; public entry points
    /// that accept a `MinkowskiP` (builders, dataset dispatch, runtime tree)
    /// call this to normalize exact powers and `+inf` even if the internal
    /// representation is ever constructed directly inside the crate.
    #[inline]
    pub(crate) fn canonicalize(self) -> Self {
        Self::new(self.p())
    }

    /// Build a corrupted internal state for defensive-entry-point tests only.
    #[cfg(test)]
    pub(crate) fn invalid_for_test(p: f64) -> Self {
        Self(MinkowskiPKind::General(p))
    }

    /// The numerical power `p` represented by this metric.
    #[inline]
    pub fn p(self) -> f64 {
        match self.0 {
            MinkowskiPKind::One => 1.0,
            MinkowskiPKind::Two => 2.0,
            MinkowskiPKind::Three => 3.0,
            MinkowskiPKind::Inf => f64::INFINITY,
            MinkowskiPKind::General(p) => p,
        }
    }

    /// Whether this is the Chebyshev ($L_\infty$) metric.
    #[inline]
    pub fn is_chebyshev(self) -> bool {
        matches!(self.0, MinkowskiPKind::Inf)
    }

    /// Whether this is the Euclidean ($L_2$) metric.
    #[inline]
    pub fn is_euclidean(self) -> bool {
        matches!(self.0, MinkowskiPKind::Two)
    }

    /// Whether the dense GPU shader supports this metric (`p = 2` or `inf`).
    #[inline]
    pub fn gpu_supported(self) -> bool {
        matches!(self.0, MinkowskiPKind::Two | MinkowskiPKind::Inf)
    }

    /// Whether a Type I zero-radius query counts coincident points under
    /// SciPy's KDTree ball semantics.
    ///
    /// Python passes `r = nextafter(0, -inf)` to `query_ball_point`. Finite
    /// integer powers `p >= 2` underflow that negative radius to zero in
    /// powered space, non-integer powers produce NaN, and `p = 1` or `p = inf`
    /// keep the radius negative.
    #[inline]
    pub(crate) fn zero_radius_next_down_counts_coincident(self) -> bool {
        let p = self.p();
        p.is_finite() && p >= 2.0 && p.fract() == 0.0
    }

    /// Powered distance $\sum_i |a_i - b_i|^p$ in the metric's power space.
    #[inline]
    pub fn powered_distance<const K: usize>(self, a: &[f64; K], b: &[f64; K]) -> f64 {
        combined_powered_diff::<K, _>(self, |axis| {
            let d = a[axis] - b[axis];
            if d < 0.0 { -d } else { d }
        })
    }

    /// Lower bound on the powered distance from `query` to any point inside
    /// the axis-aligned bounding box `[lo, hi]`.
    ///
    /// For every axis the closest point in the interval contributes
    /// `max(lo - q, q - hi, 0)`, raised to `p` and summed (maximum for `p = inf`).
    #[inline]
    pub fn powered_lower_bound<const K: usize>(
        self,
        lo: &[f64; K],
        hi: &[f64; K],
        query: &[f64; K],
    ) -> f64 {
        combined_powered_diff::<K, _>(self, |axis| {
            let q = query[axis];
            if q < lo[axis] {
                lo[axis] - q
            } else if q > hi[axis] {
                q - hi[axis]
            } else {
                0.0
            }
        })
    }

    /// Apply the `1/p` root, converting a powered distance into a radius.
    #[inline]
    pub fn root(self, powered: f64) -> f64 {
        match self.0 {
            MinkowskiPKind::One | MinkowskiPKind::Inf => powered,
            MinkowskiPKind::Two => powered.sqrt(),
            MinkowskiPKind::Three => powered.powf(1.0 / 3.0),
            MinkowskiPKind::General(p) => powered.powf(1.0 / p),
        }
    }

    /// Raise a radius to the metric power, converting it to powered space.
    #[inline]
    pub fn powered_radius(self, radius: f64) -> f64 {
        match self.0 {
            MinkowskiPKind::One | MinkowskiPKind::Inf => radius,
            MinkowskiPKind::Two => radius * radius,
            MinkowskiPKind::Three => radius.powf(3.0),
            MinkowskiPKind::General(p) => pow_abs(radius, p),
        }
    }

    /// Alias for [`Self::powered_radius`].
    #[inline]
    pub fn radius_power(self, radius: f64) -> f64 {
        self.powered_radius(radius)
    }

    /// Lp distance $\left(\sum_i |a_i - b_i|^p\right)^{1/p}$.
    #[inline]
    pub fn distance<const K: usize>(self, a: &[f64; K], b: &[f64; K]) -> f64 {
        self.root(self.powered_distance(a, b))
    }
}

/// Compute a powered combination of per-axis non-negative differences without
/// materialising a difference array. Specialized integer powers avoid `powf`.
#[inline]
fn combined_powered_diff<const K: usize, F>(metric: MinkowskiP, mut diff: F) -> f64
where
    F: FnMut(usize) -> f64,
{
    match metric.0 {
        MinkowskiPKind::One => {
            let mut acc = 0.0;
            for axis in 0..K {
                acc += diff(axis);
            }
            acc
        }
        MinkowskiPKind::Two => {
            let mut acc = 0.0;
            for axis in 0..K {
                let d = diff(axis);
                acc += d * d;
            }
            acc
        }
        MinkowskiPKind::Three => {
            let mut acc = 0.0;
            for axis in 0..K {
                acc += diff(axis).powf(3.0);
            }
            acc
        }
        MinkowskiPKind::Inf => {
            let mut acc = 0.0_f64;
            for axis in 0..K {
                let d = diff(axis);
                if d > acc {
                    acc = d;
                }
            }
            acc
        }
        MinkowskiPKind::General(p) => {
            let mut acc = 0.0;
            for axis in 0..K {
                acc += pow_abs(diff(axis), p);
            }
            acc
        }
    }
}

/// `x^p` for non-negative `x`.
#[inline]
fn pow_abs(x: f64, p: f64) -> f64 {
    x.powf(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn validation_and_classification() {
        assert_eq!(MinkowskiP::new(1.0), MinkowskiP::ONE);
        assert_eq!(MinkowskiP::new(2.0), MinkowskiP::TWO);
        assert_eq!(MinkowskiP::new(3.0), MinkowskiP::THREE);
        assert_eq!(MinkowskiP::new(f64::INFINITY), MinkowskiP::INF);
        assert!(matches!(
            MinkowskiP::new(f64::INFINITY).kind(),
            MinkowskiPKind::Inf
        ));
        assert_eq!(
            MinkowskiP::new(1.5),
            MinkowskiP(MinkowskiPKind::General(1.5))
        );
        assert_eq!(
            MinkowskiP::new(2.0001),
            MinkowskiP(MinkowskiPKind::General(2.0001))
        );

        for invalid in [f64::NAN, 0.0, 0.5, 0.999, -1.0, f64::NEG_INFINITY] {
            assert!(!MinkowskiP::is_valid(invalid));
            assert!(MinkowskiP::try_new(invalid).is_err());
            assert!(std::panic::catch_unwind(|| MinkowskiP::new(invalid)).is_err());
        }
        assert!(MinkowskiP::is_valid(f64::INFINITY));
        assert!(MinkowskiP::is_valid(1.0));
    }

    #[test]
    fn corrupted_internal_states_are_canonicalized_or_rejected() {
        // Public API cannot create these states, but entry-point
        // canonicalization must still normalize +inf and reject invalid p.
        let normalized_inf = MinkowskiP(MinkowskiPKind::General(f64::INFINITY)).canonicalize();
        assert_eq!(normalized_inf, MinkowskiP::INF);
        assert_eq!(normalized_inf.p(), f64::INFINITY);
        assert_eq!(normalized_inf.distance(&[2.0], &[0.0]), 2.0);

        for invalid in [f64::NAN, 0.0, 0.5, -1.0, f64::NEG_INFINITY] {
            assert!(
                std::panic::catch_unwind(|| {
                    MinkowskiP(MinkowskiPKind::General(invalid)).canonicalize()
                })
                .is_err()
            );
        }
    }

    #[test]
    fn public_entry_points_reject_corrupted_internal_state_and_normalize_inf() {
        use crate::estimators::approaches::common_nd::runtime_tree::RuntimeKdTree;
        use crate::estimators::approaches::expfam::kozachenko_leonenko::KozachenkoLeonenkoEntropy;

        let data = ndarray::array![[0.0], [1.0], [2.0]];
        let points = [[0.0_f64], [1.0], [2.0]];
        let normalized = KozachenkoLeonenkoEntropy::<1>::new(data.clone(), 1, 0.0)
            .with_metric(MinkowskiP::invalid_for_test(f64::INFINITY));
        assert_eq!(normalized.metric, MinkowskiP::INF);
        assert_eq!(
            RuntimeKdTree::new(&points, MinkowskiP::invalid_for_test(f64::INFINITY)).metric(),
            MinkowskiP::INF
        );
        for bad in [f64::NAN, -1.0, 0.0, 0.5, f64::NEG_INFINITY] {
            assert!(
                std::panic::catch_unwind(|| {
                    let _ = KozachenkoLeonenkoEntropy::<1>::new(data.clone(), 1, 0.0)
                        .with_metric(MinkowskiP::invalid_for_test(bad));
                })
                .is_err()
            );
            assert!(
                std::panic::catch_unwind(|| {
                    let _ = RuntimeKdTree::new(&points, MinkowskiP::invalid_for_test(bad));
                })
                .is_err()
            );
        }
    }

    #[test]
    fn helpers_match_independent_lp_norm() {
        let a: [f64; 3] = [1.0, -2.0, 3.5];
        let b: [f64; 3] = [-0.5, 4.0, 1.0];
        for p in [1.0, 1.5, 2.0, 2.5, 3.0, f64::INFINITY] {
            let metric = MinkowskiP::new(p);
            let expected_powered = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs().powf(p))
                .sum::<f64>();
            let powered = metric.powered_distance(&a, &b);
            if p.is_infinite() {
                assert_abs_diff_eq!(powered, 6.0, epsilon = 1e-12);
                assert_abs_diff_eq!(metric.root(powered), 6.0, epsilon = 1e-12);
            } else {
                assert_abs_diff_eq!(powered, expected_powered, epsilon = 1e-12);
                let expected = expected_powered.powf(1.0 / p);
                assert_abs_diff_eq!(metric.distance(&a, &b), expected, epsilon = 1e-12);
                assert_abs_diff_eq!(metric.root(powered), expected, epsilon = 1e-12);
                assert_abs_diff_eq!(
                    metric.powered_radius(metric.distance(&a, &b)),
                    powered,
                    epsilon = 1e-10
                );
            }
        }
    }

    #[test]
    fn lower_bound_is_attained_inside_box() {
        let lo = [0.0, 0.0];
        let hi = [1.0, 1.0];
        for p in [1.0, 1.5, 2.0, 3.0, f64::INFINITY] {
            let metric = MinkowskiP::new(p);
            assert_eq!(metric.powered_lower_bound(&lo, &hi, &[0.5, 0.5]), 0.0);
            let inside_corner = metric.powered_distance(&lo, &[0.5, 0.5]);
            assert!(metric.powered_lower_bound(&lo, &hi, &[0.5, 0.5]) <= inside_corner);
            let q = [-1.0, 2.0];
            assert_abs_diff_eq!(
                metric.powered_lower_bound(&lo, &hi, &q),
                metric.powered_distance(&[0.0, 1.0], &q),
                epsilon = 1e-12
            );
        }
    }
}
