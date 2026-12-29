// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Kraskov-Stögbauer-Grassberger (KSG) Estimators
//!
//! The Kraskov-Stögbauer-Grassberger (KSG) method is a non-parametric estimation technique
//! for mutual information and related measures based on k-nearest neighbor (kNN) distances.
//!
//! ## Overview
//!
//! KSG avoids explicit density estimation by leveraging properties of kNN distances,
//! similar to the Kozachenko-Leonenko entropy estimator. It is designed to cancel out
//! errors in marginal and joint entropy estimates that would otherwise arise from
//! different dimensionalities.
//!
//! This module implements:
//! - **Mutual Information (MI)**: $I(X; Y)$
//! - **Conditional Mutual Information (CMI)**: $I(X; Y | Z)$
//! - **Transfer Entropy (TE)**: $T_{X \to Y}$
//! - **Conditional Transfer Entropy (CTE)**: $T_{X \to Y | Z}$
//!
//! ## Algorithms: Type I and Type II
//!
//! The KSG method supports two variants that differ in how they count neighbors in
//! marginal spaces and the specific formula used:
//!
//! ### Type I (Algorithm 1)
//! Uses strict inequality for neighbor counting in marginal spaces (distance $< \epsilon$).
//!
//! For MI, the formula is:
//! $$I(X; Y) = \psi(k) + \psi(N) - \frac{1}{N} \sum_{i=1}^{N} [\psi(n_x(i) + 1) + \psi(n_y(i) + 1)]$$
//!
//! where $n_x(i)$ is the number of points in the $X$-marginal space with distance strictly
//! less than the distance to the $k$-th neighbor in the joint space.
//!
//! ### Type II (Algorithm 2)
//! Uses non-strict inequality (distance $\le \epsilon$) and a modified formula:
//! $$I(X; Y) = \psi(k) - 1/k + \psi(N) - \frac{1}{N} \sum_{i=1}^{N} [\psi(n_x(i)) + \psi(n_y(i))]$$
//!
//! where $n_x(i)$ now includes points at distance $\le \epsilon$.
//!
//! ## Conditional Measures
//!
//! ### Conditional Mutual Information (CMI)
//! For CMI, the KSG estimator uses:
//! $$I(X; Y | Z) = \psi(k) + \langle \psi(n_{z}(i) + 1) - \psi(n_{xz}(i) + 1) - \psi(n_{yz}(i) + 1) \rangle$$
//!
//! ### Transfer Entropy (TE)
//! TE is estimated as a conditional mutual information $I(Y_{\mathrm{future}}; X_{\mathrm{past}} | Y_{\mathrm{past}})$:
//! $$T_{X \to Y} = \psi(k) + \langle \psi(n_{Y_{\mathrm{past}}} + 1) - \psi(n_{Y_{\mathrm{future}}, Y_{\mathrm{past}}} + 1) - \psi(n_{Y_{\mathrm{past}}, X_{\mathrm{past}}} + 1) \rangle$$
//!
//! ## See Also
//! - [Mutual Information Guide](crate::guide::mutual_information) — Conceptual background
//! - [Transfer Entropy Guide](crate::guide::transfer_entropy) — Directed information flow
//! - [Kozachenko-Leonenko](super::kozachenko_leonenko) — kNN-based entropy
//!
//! ## References
//!
//! - [Kraskov et al., 2004](crate::guide::references#ksg2004)
//! - [Frenzel & Pompe, 2007](crate::guide::references#frenzel2007)

use ndarray::{Array1, Array2, Axis, concatenate};
use statrs::function::gamma::digamma;

pub use super::utils::KsgType;
use super::utils::add_noise;
use crate::estimators::approaches::common_nd::dataset::NdDataset;
use crate::estimators::approaches::common_nd::metric::{MinkowskiP, MinkowskiPKind};
#[cfg(feature = "parallel")]
use crate::estimators::parallel::{PARALLEL_MIN_QUERIES, chunked_map};
use crate::estimators::traits::{
    ConditionalTransferEntropyEstimator, GlobalValue, LocalValues, MutualInformationEstimator,
    OptionalLocalValues, TransferEntropyEstimator,
};
use crate::estimators::utils::te_slicing::{cte_observations_const, te_observations_const};

/// Counts points within `eps` of `query` in `tree` (Chebyshev or squared-Euclidean,
/// matching `use_chebyshev`), using strict-exclusive boundaries when `exclusive`.
///
/// Count-only: uses kiddo's public `.visit()` so no result `Vec` is materialised —
/// the KSG marginal/conditional neighbour counting only needs the count.
/// Reference ball counter kept as the test oracle for [`SortedSpace`]:
/// production paths all go through the sorted-window scan.
#[cfg(test)]
use crate::estimators::approaches::common_nd::KdTreeExpfam;
#[cfg(test)]
use kiddo::{Chebyshev, Donnelly, QueryScratch, SquaredEuclidean};

#[cfg(test)]
fn count_neighbors_within<const K: usize>(
    tree: &KdTreeExpfam<K>,
    query: &[f64; K],
    eps: f64,
    use_chebyshev: bool,
    exclusive: bool,
    scratch: &mut QueryScratch<Donnelly<3>, f64, K>,
) -> usize {
    let mut count = 0usize;
    if use_chebyshev {
        if exclusive {
            tree.query(query)
                .within::<Chebyshev<f64>>(eps)
                .exclusive_boundaries()
                .unsorted()
                .with_scratch(scratch)
                .visit(|_| count += 1);
        } else {
            tree.query(query)
                .within::<Chebyshev<f64>>(eps)
                .unsorted()
                .with_scratch(scratch)
                .visit(|_| count += 1);
        }
    } else if exclusive {
        tree.query(query)
            .within::<SquaredEuclidean<f64>>(eps.powi(2))
            .exclusive_boundaries()
            .unsorted()
            .with_scratch(scratch)
            .visit(|_| count += 1);
    } else {
        tree.query(query)
            .within::<SquaredEuclidean<f64>>(eps.powi(2))
            .unsorted()
            .with_scratch(scratch)
            .visit(|_| count += 1);
    }
    count
}

#[inline]
fn ksg_type1_marginal_count<const D: usize>(
    sorted: &SortedSpace<D>,
    point: &[f64; D],
    eps: f64,
    metric: MinkowskiP,
) -> usize {
    if eps > 0.0 {
        sorted.count_within(point, eps, true).saturating_sub(1)
    } else if eps == 0.0 && metric.zero_radius_next_down_counts_coincident() {
        sorted.count_within(point, 0.0, false)
    } else {
        0
    }
}

macro_rules! impl_ksg_mi {
    ($name:ident, $num_rvs:expr, ($($d_param:ident),*), ($($d_idx:expr),*)) => {
        #[doc = concat!("KSG (kNN-based) mutual information estimator for ", stringify!($num_rvs), " random variables")]
        ///
        /// ## Theory
        ///
        /// For two variables, the KSG Type I formula is:
        /// $$I(X; Y) = \psi(k) + \psi(N) - \frac{1}{N} \sum_{i=1}^{N} [\psi(n_x(i) + 1) + \psi(n_y(i) + 1)]$$
        ///
        /// For $m$ variables, this generalizes to:
        /// $$I(X_1; \ldots; X_m) = \psi(k) + (m-1)\psi(N) - \left\langle \sum_{j=1}^m \psi(n_{j} + 1) \right\rangle$$
        ///
        /// See the [Mutual Information Guide](crate::guide::mutual_information) for conceptual background.
        pub struct $name<const D_JOINT: usize, $(const $d_param: usize),*> {
            pub k: usize,
            pub ksg_type: KsgType,
            pub data: Vec<Array2<f64>>,
            pub base: f64,
            pub noise_level: f64,
            pub metric: MinkowskiP,
        }

        impl<const D_JOINT: usize, $(const $d_param: usize),*> $name<D_JOINT, $($d_param),*> {
            pub fn new(series: &[Array2<f64>], k: usize, noise_level: f64) -> Self {
                assert_eq!(series.len(), $num_rvs, "Number of series must match estimator type");
                let noisy_data = series.iter().map(|s| add_noise(s.clone(), noise_level)).collect();
                Self {
                    k,
                    ksg_type: KsgType::Type1,
                    data: noisy_data,
                    base: std::f64::consts::E,
                    noise_level,
                    metric: MinkowskiP::INF, // Chebyshev is standard for KSG
                }
            }

            pub fn with_type(mut self, ksg_type: KsgType) -> Self {
                self.ksg_type = ksg_type;
                self
            }

            pub fn with_base(mut self, base: f64) -> Self {
                self.base = base;
                self
            }

            /// Select the Minkowski power `p >= 1` (finite or `+inf`).
            ///
            /// `p = 1`, `2`, `3`, and `+inf` use specialized KD-tree metrics; other
            /// finite values use the scalar runtime KD-tree. Metrics other than `p = 2`
            /// and `p = +inf` always run on the CPU (the dense GPU tier falls back).
            ///
            /// # Panics
            /// Panics if `p` is `NaN`, less than `1`, or negative infinity.
            pub fn with_minkowski_p(self, p: f64) -> Self {
                self.with_metric(MinkowskiP::new(p))
            }

            /// Select a validated metric, canonicalized before use.
            ///
            /// Prefer [`Self::with_minkowski_p`] when starting from a numeric power.
            pub fn with_metric(mut self, metric: MinkowskiP) -> Self {
                self.metric = metric.canonicalize();
                self
            }

            /// Compatibility shim for the legacy Chebyshev flag (`true = inf`, `false = 2`).
            ///
            /// Prefer [`Self::with_minkowski_p`] for explicit metric selection.
            pub fn with_chebyshev(self, use_chebyshev: bool) -> Self {
                self.with_metric(MinkowskiP::from_chebyshev(use_chebyshev))
            }

            /// Legacy read-only compatibility accessor: whether the selected metric is
            /// Chebyshev (`p = +inf`).
            ///
            /// Derived from the authoritative [`Self::metric`]; use
            /// [`Self::with_chebyshev`] or [`Self::with_minkowski_p`] to change it.
            pub fn use_chebyshev(&self) -> bool {
                self.metric.is_chebyshev()
            }

            fn compute_local_mi(&self) -> Array1<f64>
            {
                let n_samples = self.data[0].nrows();
                let metric = self.metric.canonicalize();
                let joint_data = concatenate(
                    Axis(1),
                    &self.data.iter().map(|d| d.view()).collect::<Vec<_>>(),
                ).unwrap();

                // 1. Find k-th neighbor distance in joint space
                let joint_points = NdDataset::<D_JOINT>::points_as_vec(joint_data);
                let epsilons: Vec<f64> = super::utils::kth_neighbor_radii_points::<D_JOINT>(
                    &joint_points,
                    self.k,
                    metric,
                );

                // 2. Count neighbours in marginal spaces within epsilon
                let mut marginal_counts = Vec::new();
                $(
                    let m_data = self.data[$d_idx].view();
                    let m_points = NdDataset::<$d_param>::points_as_vec(m_data.to_owned());
                    let m_sorted = SortedSpace::new(m_points.clone(), metric);

                    #[cfg_attr(not(feature = "parallel"), allow(unused_labels))]

                    let counts: Vec<f64> = 'counts: {
                        #[cfg(feature = "parallel")]
                        if n_samples >= PARALLEL_MIN_QUERIES
                            && rayon::current_num_threads() > 1
                        {
                            break 'counts chunked_map(n_samples, || (), |_, i| {
                                let p = &m_points[i];
                                let eps = epsilons[i];
                                let count = if self.ksg_type == KsgType::Type1 {
                                    ksg_type1_marginal_count(&m_sorted, p, eps, metric)
                                } else {
                                    m_sorted.count_within(p, eps, false)
                                };
                                count as f64
                            });
                        }
                        let mut counts = Vec::with_capacity(n_samples);
                        for i in 0..n_samples {
                            let p = &m_points[i];
                            let eps = epsilons[i];

                            let count = if self.ksg_type == KsgType::Type1 {
                                ksg_type1_marginal_count(&m_sorted, p, eps, metric)
                            } else {
                                m_sorted.count_within(p, eps, false)
                            };

                            counts.push(count as f64);
                        }
                        counts
                    };
                    marginal_counts.push(counts);
                )*

                let mut local_mi = Array1::zeros(n_samples);
                let ln_base = self.base.ln();
                let digamma_k = digamma(self.k as f64);
                let inv_ln_base = 1.0 / ln_base;
                let inv_k = 1.0 / (self.k as f64);
                let term_n = ($num_rvs as f64 - 1.0) * digamma(n_samples as f64);

                for i in 0..n_samples {
                    if self.ksg_type == KsgType::Type1 {
                        let mut sum_psi_ni_plus_1 = 0.0;
                        for m_idx in 0..$num_rvs {
                            let ni = marginal_counts[m_idx][i];
                            sum_psi_ni_plus_1 += digamma(ni + 1.0);
                        }
                        // Type I: I = psi(k) - <sum psi(ni+1)> + (m-1)psi(N)
                        local_mi[i] = (digamma_k - sum_psi_ni_plus_1 + term_n) * inv_ln_base;
                    } else {
                        // Type II: I = psi(k) - 1/k - <sum psi(ni)> + (m-1)psi(N)
                        let mut sum_psi_ni = 0.0;
                        for m_idx in 0..$num_rvs {
                            let ni = marginal_counts[m_idx][i];
                            sum_psi_ni += digamma(ni);
                        }
                        local_mi[i] = (digamma_k - inv_k - sum_psi_ni + term_n) * inv_ln_base;
                    }
                }
                local_mi
            }
        }

        impl<const D_JOINT: usize, $(const $d_param: usize),*> GlobalValue for $name<D_JOINT, $($d_param),*> {
            fn global_value(&self) -> f64 {
                self.local_values().mean().unwrap_or(0.0)
            }
        }

        impl<const D_JOINT: usize, $(const $d_param: usize),*> OptionalLocalValues for $name<D_JOINT, $($d_param),*> {
            fn supports_local(&self) -> bool { true }
            fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
                Ok(self.local_values())
            }
        }

        impl<const D_JOINT: usize, $(const $d_param: usize),*> MutualInformationEstimator for $name<D_JOINT, $($d_param),*> {}

         impl<const D_JOINT: usize, $(const $d_param: usize),*> LocalValues for $name<D_JOINT, $($d_param),*> {
            fn local_values(&self) -> Array1<f64> {
                self.compute_local_mi()
            }
        }
    };
}

impl_ksg_mi!(KsgMutualInformation2, 2, (D1, D2), (0, 1));
impl_ksg_mi!(KsgMutualInformation3, 3, (D1, D2, D3), (0, 1, 2));
impl_ksg_mi!(KsgMutualInformation4, 4, (D1, D2, D3, D4), (0, 1, 2, 3));
impl_ksg_mi!(
    KsgMutualInformation5,
    5,
    (D1, D2, D3, D4, D5),
    (0, 1, 2, 3, 4)
);
impl_ksg_mi!(
    KsgMutualInformation6,
    6,
    (D1, D2, D3, D4, D5, D6),
    (0, 1, 2, 3, 4, 5)
);

/// Smallest representable `f64` strictly greater than `x`.
fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == -0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    if x >= 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

/// A point cloud sorted once by its first coordinate, turning ball counting
/// into a window scan instead of a per-query kd-tree traversal.
///
/// For every Minkowski power $p \ge 1$, any $L_p$ ball of radius `eps` around a
/// query is contained in the axis-0 slab $\left[q_0 - \varepsilon, q_0 +
/// \varepsilon\right]$ (widened by one ulp per side), because each coordinate
/// difference is bounded by the $L_p$ norm. Scanning that slab and filtering
/// with metric-aware powered comparisons yields identical integer counts at
/// every dimensionality.
pub(crate) struct SortedSpace<const D: usize> {
    /// Points ascending by `[0]` (`total_cmp`; input contains no NaNs).
    points: Vec<[f64; D]>,
    /// Canonicalized metric shared by every query on this space.
    metric: MinkowskiP,
}

impl<const D: usize> SortedSpace<D> {
    #[inline]
    pub(crate) fn new(mut points: Vec<[f64; D]>, metric: MinkowskiP) -> Self {
        points.sort_by(|a, b| a[0].total_cmp(&b[0]));
        Self {
            points,
            metric: metric.canonicalize(),
        }
    }

    /// 1D fast path: every Lp norm is `|p - q|`, so the count is a pair of
    /// exact binary searches instead of a slab scan. The predicates use the
    /// same rounded subtraction as the value filter, so the classification
    /// is identical. Measured ~3-5x faster than the scan on KSG marginals.
    #[inline]
    fn count_within_1d(&self, q0: f64, eps: f64, exclusive: bool) -> usize {
        if exclusive {
            let left = self.points.partition_point(|p| q0 - p[0] >= eps);
            let right = left + self.points[left..].partition_point(|p| p[0] - q0 < eps);
            right - left
        } else {
            let left = self.points.partition_point(|p| q0 - p[0] > eps);
            let right = left + self.points[left..].partition_point(|p| p[0] - q0 <= eps);
            right - left
        }
    }

    /// Axis-0 slab `[start, end)` containing every point within distance `eps`
    /// on axis 0.
    ///
    /// The scan range is delimited by partitioning on the same rounded
    /// per-axis subtraction kiddo evaluates, widened by two ulps of `eps`.
    /// Widening the *radius* instead of materialising interval bounds
    /// $\left[q_0 \pm \varepsilon\right]$ sidesteps catastrophic cancellation
    /// when $q_0 \approx \mp\varepsilon$, where a naively rounded sum would
    /// truncate the slab near zero.
    #[inline]
    fn window(&self, query: &[f64; D], eps: f64) -> (usize, usize) {
        let slack = next_up(next_up(eps));
        let q0 = query[0];
        // Prefix predicates are monotone because rounding is monotone.
        let start = self.points.partition_point(|p| q0 - p[0] > slack);
        let end = start + self.points[start..].partition_point(|p| p[0] - q0 <= slack);
        (start, end)
    }

    /// Chebyshev scan, keeping the exact kiddo floating-point expression.
    /// Strict and inclusive comparisons are separate loops (selected before
    /// scanning) so LLVM vectorises each branch-free.
    #[inline]
    fn count_within_chebyshev(&self, query: &[f64; D], eps: f64, exclusive: bool) -> usize {
        if D == 1 {
            return self.count_within_1d(query[0], eps, exclusive);
        }
        let (start, end) = self.window(query, eps);
        macro_rules! scan_chebyshev {
            ($op:tt) => {
                self.points[start..end]
                    .iter()
                    .filter(|p| {
                        let d = p
                            .iter()
                            .zip(query.iter())
                            .map(|(pi, qi)| (pi - qi).abs())
                            .fold(0.0_f64, f64::max);
                        d $op eps
                    })
                    .count()
            };
        }
        if exclusive {
            scan_chebyshev!(<)
        } else {
            scan_chebyshev!(<=)
        }
    }

    /// Squared-Euclidean scan.
    #[inline]
    fn count_within_euclidean(&self, query: &[f64; D], eps: f64, exclusive: bool) -> usize {
        if D == 1 {
            return self.count_within_1d(query[0], eps, exclusive);
        }
        if exclusive && eps <= 0.0 {
            return 0;
        }
        // Strict Type-I counting mirrors Python's
        // `query_ball_point(r=nextafter(eps, -inf))`: inclusive in the
        // powered radius at one step below `eps`.
        let radius = if exclusive && eps.is_finite() {
            eps.next_down()
        } else {
            eps
        };
        let e2 = radius * radius;
        let (start, end) = self.window(query, eps);
        self.points[start..end]
            .iter()
            .filter(|p| {
                let mut d2 = 0.0;
                for (pi, qi) in p.iter().zip(query.iter()) {
                    d2 += (pi - qi) * (pi - qi);
                }
                d2 <= e2
            })
            .count()
    }

    /// General powered-distance scan (`p = 1`, `3`, or arbitrary finite `p`).
    #[inline]
    fn count_within_general(&self, query: &[f64; D], eps: f64, exclusive: bool) -> usize {
        if D == 1 {
            return self.count_within_1d(query[0], eps, exclusive);
        }
        if exclusive && eps <= 0.0 {
            return 0;
        }
        let radius = if exclusive && eps.is_finite() {
            eps.next_down()
        } else {
            eps
        };
        let powered_eps = self.metric.powered_radius(radius);
        let (start, end) = self.window(query, eps);
        self.points[start..end]
            .iter()
            .filter(|p| self.metric.powered_distance(p, query) <= powered_eps)
            .count()
    }

    /// Raw neighbour count within `eps` of `query`, self included, matching
    /// Python's KSG `query_ball_point` convention for every $p \ge 1$ and both
    /// boundary modes (the test-only [`count_neighbors_within`] reference covers
    /// the specialized Chebyshev/Euclidean cases).
    pub(crate) fn count_within(&self, query: &[f64; D], eps: f64, exclusive: bool) -> usize {
        if D == 1 {
            return self.count_within_1d(query[0], eps, exclusive);
        }
        match self.metric.kind() {
            MinkowskiPKind::Inf => self.count_within_chebyshev(query, eps, exclusive),
            MinkowskiPKind::Two => self.count_within_euclidean(query, eps, exclusive),
            _ => self.count_within_general(query, eps, exclusive),
        }
    }
}

/// Compile-time metric scan selected once per estimator, keeping the hot
/// query loops free of per-query metric-kind dispatch.
trait MetricScan {
    fn count_within<const D: usize>(
        space: &SortedSpace<D>,
        query: &[f64; D],
        eps: f64,
        exclusive: bool,
    ) -> usize;
}

struct ChebyshevScan;
struct EuclideanScan;
struct GeneralScan;

impl MetricScan for ChebyshevScan {
    #[inline]
    fn count_within<const D: usize>(
        space: &SortedSpace<D>,
        query: &[f64; D],
        eps: f64,
        exclusive: bool,
    ) -> usize {
        space.count_within_chebyshev(query, eps, exclusive)
    }
}

impl MetricScan for EuclideanScan {
    #[inline]
    fn count_within<const D: usize>(
        space: &SortedSpace<D>,
        query: &[f64; D],
        eps: f64,
        exclusive: bool,
    ) -> usize {
        space.count_within_euclidean(query, eps, exclusive)
    }
}

impl MetricScan for GeneralScan {
    #[inline]
    fn count_within<const D: usize>(
        space: &SortedSpace<D>,
        query: &[f64; D],
        eps: f64,
        exclusive: bool,
    ) -> usize {
        space.count_within_general(query, eps, exclusive)
    }
}

/// Per-sample local CMI values for a space scan selected once by the caller.
///
/// `S` monomorphises the metric-specific neighbour counting so the sample loop
/// pays no per-query metric-kind dispatch.
#[allow(clippy::too_many_arguments)]
fn local_cmi_values<const D1C: usize, const D2C: usize, const DC: usize, S: MetricScan>(
    n_samples: usize,
    k: usize,
    ksg_type: KsgType,
    base: f64,
    epsilons: &[f64],
    metric: MinkowskiP,
    xz_sorted: &SortedSpace<D1C>,
    xz_points: &[[f64; D1C]],
    yz_sorted: &SortedSpace<D2C>,
    yz_points: &[[f64; D2C]],
    z_sorted: &SortedSpace<DC>,
    z_points: &[[f64; DC]],
) -> Array1<f64> {
    let ln_base = base.ln();
    let digamma_k = digamma(k as f64);
    let inv_ln_base = 1.0 / ln_base;
    let inv_k = 1.0 / (k as f64);

    #[cfg_attr(not(feature = "parallel"), allow(unused_labels))]
    'cmi: {
        #[cfg(feature = "parallel")]
        if n_samples >= PARALLEL_MIN_QUERIES && rayon::current_num_threads() > 1 {
            break 'cmi Array1::from(chunked_map(
                n_samples,
                || (),
                |_, i| {
                    let eps = epsilons[i];
                    let (cxz, cyz, cz) = if ksg_type == KsgType::Type1 {
                        if eps > 0.0 {
                            (
                                S::count_within(xz_sorted, &xz_points[i], eps, true) as i32 - 1,
                                S::count_within(yz_sorted, &yz_points[i], eps, true) as i32 - 1,
                                S::count_within(z_sorted, &z_points[i], eps, true) as i32 - 1,
                            )
                        } else if eps == 0.0 && metric.zero_radius_next_down_counts_coincident() {
                            (
                                S::count_within(xz_sorted, &xz_points[i], 0.0, false) as i32,
                                S::count_within(yz_sorted, &yz_points[i], 0.0, false) as i32,
                                S::count_within(z_sorted, &z_points[i], 0.0, false) as i32,
                            )
                        } else {
                            (0, 0, 0)
                        }
                    } else {
                        (
                            S::count_within(xz_sorted, &xz_points[i], eps, false) as i32,
                            S::count_within(yz_sorted, &yz_points[i], eps, false) as i32,
                            S::count_within(z_sorted, &z_points[i], eps, false) as i32,
                        )
                    };
                    if ksg_type == KsgType::Type1 {
                        (digamma_k + digamma(cz as f64 + 1.0)
                            - digamma(cxz as f64 + 1.0)
                            - digamma(cyz as f64 + 1.0))
                            * inv_ln_base
                    } else {
                        (digamma_k - inv_k + digamma(cz as f64)
                            - digamma(cxz as f64)
                            - digamma(cyz as f64))
                            * inv_ln_base
                    }
                },
            ));
        }
        let mut local_cmi = Array1::zeros(n_samples);
        for i in 0..n_samples {
            let eps = epsilons[i];

            let (count_xz, count_yz, count_z) = if ksg_type == KsgType::Type1 {
                if eps > 0.0 {
                    let raw_xz = S::count_within(xz_sorted, &xz_points[i], eps, true);
                    let raw_yz = S::count_within(yz_sorted, &yz_points[i], eps, true);
                    let raw_z = S::count_within(z_sorted, &z_points[i], eps, true);
                    (raw_xz as i32 - 1, raw_yz as i32 - 1, raw_z as i32 - 1)
                } else if eps == 0.0 && metric.zero_radius_next_down_counts_coincident() {
                    let c_xz = S::count_within(xz_sorted, &xz_points[i], 0.0, false);
                    let c_yz = S::count_within(yz_sorted, &yz_points[i], 0.0, false);
                    let c_z = S::count_within(z_sorted, &z_points[i], 0.0, false);
                    (c_xz as i32, c_yz as i32, c_z as i32)
                } else {
                    (0, 0, 0)
                }
            } else {
                // Algorithm 2 uses inclusive inequality (distance <= eps).
                // Python: query_ball_point(..., r=eps, p=inf, ...)
                let raw_xz = S::count_within(xz_sorted, &xz_points[i], eps, false);
                let raw_yz = S::count_within(yz_sorted, &yz_points[i], eps, false);
                let raw_z = S::count_within(z_sorted, &z_points[i], eps, false);
                (raw_xz as i32, raw_yz as i32, raw_z as i32)
            };

            let (cxz, cyz, cz) = (count_xz, count_yz, count_z);

            if ksg_type == KsgType::Type1 {
                // local_cmi = digamma(k) + [digamma(cz + 1) - sum(digamma(c + 1) for c in counts)]
                local_cmi[i] = (digamma_k + digamma(cz as f64 + 1.0)
                    - digamma(cxz as f64 + 1.0)
                    - digamma(cyz as f64 + 1.0))
                    * inv_ln_base;
            } else {
                // local_cmi = digamma(k) - 1.0/k + [digamma(cz) - sum(digamma(c) for c in counts)]
                local_cmi[i] = (digamma_k - inv_k + digamma(cz as f64)
                    - digamma(cxz as f64)
                    - digamma(cyz as f64))
                    * inv_ln_base;
            }
        }
        local_cmi
    }
}

/// KSG (kNN-based) conditional mutual information estimator.
///
/// ## Theory
///
/// The KSG estimator for CMI uses the following formula:
/// $$I(X; Y \mid Z) = \psi(k) + \langle \psi(n_{z} + 1) - \psi(n_{xz} + 1) - \psi(n_{yz} + 1) \rangle$$
///
/// where $n_z, n_{xz}, n_{yz}$ are neighbor counts in the respective subspaces defined
/// by the distance to the $k$-th neighbor in the joint $(X, Y, Z)$ space.
///
/// See the [Conditional MI Guide](crate::guide::cond_mi) for conceptual background.
pub struct KsgConditionalMutualInformation<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> {
    pub k: usize,
    pub ksg_type: KsgType,
    pub data: Vec<Array2<f64>>,
    pub cond: Array2<f64>,
    pub base: f64,
    pub noise_level: f64,
    pub metric: MinkowskiP,
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> KsgConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
    pub fn new(series: &[Array2<f64>], cond: &Array2<f64>, k: usize, noise_level: f64) -> Self {
        assert_eq!(series.len(), 2, "CMI expects 2 random variables");
        let noisy_data = series
            .iter()
            .map(|s| add_noise(s.clone(), noise_level))
            .collect();
        let noisy_cond = add_noise(cond.clone(), noise_level);
        Self {
            k,
            ksg_type: KsgType::Type1,
            data: noisy_data,
            cond: noisy_cond,
            base: std::f64::consts::E,
            noise_level,
            metric: MinkowskiP::INF,
        }
    }

    pub fn with_type(mut self, ksg_type: KsgType) -> Self {
        self.ksg_type = ksg_type;
        self
    }

    pub fn with_base(mut self, base: f64) -> Self {
        self.base = base;
        self
    }

    /// Select the Minkowski power `p >= 1` (finite or `+inf`).
    ///
    /// `p = 1`, `2`, `3`, and `+inf` use specialized KD-tree metrics; other
    /// finite values use the scalar runtime KD-tree. Metrics other than `p = 2`
    /// and `p = +inf` always run on the CPU (the dense GPU tier falls back).
    ///
    /// # Panics
    /// Panics if `p` is `NaN`, less than `1`, or negative infinity.
    pub fn with_minkowski_p(self, p: f64) -> Self {
        self.with_metric(MinkowskiP::new(p))
    }

    /// Select a validated metric, canonicalized before use.
    ///
    /// Prefer [`Self::with_minkowski_p`] when starting from a numeric power.
    pub fn with_metric(mut self, metric: MinkowskiP) -> Self {
        self.metric = metric.canonicalize();
        self
    }

    /// Compatibility shim for the legacy Chebyshev flag (`true = inf`, `false = 2`).
    ///
    /// Prefer [`Self::with_minkowski_p`] for explicit metric selection.
    pub fn with_chebyshev(self, use_chebyshev: bool) -> Self {
        self.with_metric(MinkowskiP::from_chebyshev(use_chebyshev))
    }

    /// Legacy read-only compatibility accessor: whether the selected metric is
    /// Chebyshev (`p = +inf`).
    ///
    /// Derived from the authoritative [`Self::metric`]; use
    /// [`Self::with_chebyshev`] or [`Self::with_minkowski_p`] to change it.
    pub fn use_chebyshev(&self) -> bool {
        self.metric.is_chebyshev()
    }

    fn compute_local_cmi(&self) -> Array1<f64> {
        let n_samples = self.data[0].nrows();
        let metric = self.metric.canonicalize();
        // Joint: (X, Y, Z)
        let joint_all = concatenate(
            Axis(1),
            &[self.data[0].view(), self.data[1].view(), self.cond.view()],
        )
        .unwrap();

        let joint_points = NdDataset::<D_JOINT>::points_as_vec(joint_all);
        let epsilons: Vec<f64> =
            super::utils::kth_neighbor_radii_points::<D_JOINT>(&joint_points, self.k, metric);

        // Marginal/Conditional spaces: (X, Z), (Y, Z), (Z)
        let xz = concatenate(Axis(1), &[self.data[0].view(), self.cond.view()]).unwrap();
        let yz = concatenate(Axis(1), &[self.data[1].view(), self.cond.view()]).unwrap();
        let z = self.cond.view();

        let xz_points = NdDataset::<D1_COND>::points_as_vec(xz);
        let yz_points = NdDataset::<D2_COND>::points_as_vec(yz);
        let z_points = NdDataset::<D_COND>::points_as_vec(z.to_owned());

        let xz_sorted = SortedSpace::new(xz_points.clone(), metric);
        let yz_sorted = SortedSpace::new(yz_points.clone(), metric);
        let z_sorted = SortedSpace::new(z_points.clone(), metric);

        match metric.kind() {
            MinkowskiPKind::Inf => local_cmi_values::<D1_COND, D2_COND, D_COND, ChebyshevScan>(
                n_samples,
                self.k,
                self.ksg_type,
                self.base,
                &epsilons,
                metric,
                &xz_sorted,
                &xz_points,
                &yz_sorted,
                &yz_points,
                &z_sorted,
                &z_points,
            ),
            MinkowskiPKind::Two => local_cmi_values::<D1_COND, D2_COND, D_COND, EuclideanScan>(
                n_samples,
                self.k,
                self.ksg_type,
                self.base,
                &epsilons,
                metric,
                &xz_sorted,
                &xz_points,
                &yz_sorted,
                &yz_points,
                &z_sorted,
                &z_points,
            ),
            _ => local_cmi_values::<D1_COND, D2_COND, D_COND, GeneralScan>(
                n_samples,
                self.k,
                self.ksg_type,
                self.base,
                &epsilons,
                metric,
                &xz_sorted,
                &xz_points,
                &yz_sorted,
                &yz_points,
                &z_sorted,
                &z_points,
            ),
        }
    }
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> GlobalValue for KsgConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
    fn global_value(&self) -> f64 {
        self.local_values().mean().unwrap_or(0.0)
    }
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> OptionalLocalValues
    for KsgConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
    fn supports_local(&self) -> bool {
        true
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        Ok(self.local_values())
    }
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> crate::estimators::traits::ConditionalMutualInformationEstimator
    for KsgConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> LocalValues for KsgConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
    fn local_values(&self) -> Array1<f64> {
        self.compute_local_cmi()
    }
}

/// KSG-based transfer entropy estimator.
///
/// ## Theory
///
/// Transfer entropy is estimated as a conditional mutual information $I(Y_{\mathrm{future}}; X_{\mathrm{past}} | Y_{\mathrm{past}})$:
/// $$T_{X \to Y} = \psi(k) + \langle \psi(n_{Y_{\mathrm{past}}} + 1) - \psi(n_{Y_{\mathrm{future}}, Y_{\mathrm{past}}} + 1) - \psi(n_{Y_{\mathrm{past}}, X_{\mathrm{past}}} + 1) \rangle$$
///
/// See the [Transfer Entropy Guide](crate::guide::transfer_entropy) for conceptual background.
pub struct KsgTransferEntropy<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> {
    pub internal_cmi:
        KsgConditionalMutualInformation<D_SOURCE, D_TARGET, D_YP, D_JOINT, D_XP_YP, D_YF_YP>,
    /// Selected Minkowski metric, mirrored in `internal_cmi`.
    pub metric: MinkowskiP,
    /// Raw source series, retained so the estimator can be rebuilt with a
    /// resampled source (see `estimators::stats`).
    pub source: Array2<f64>,
    /// Raw destination series, retained for rebuilds.
    pub dest: Array2<f64>,
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
>
    KsgTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
    pub fn new(source: &Array2<f64>, dest: &Array2<f64>, k: usize, noise_level: f64) -> Self {
        let (yf, yp, xp) = te_observations_const::<
            f64,
            SRC_HIST,
            DEST_HIST,
            STEP_SIZE,
            D_SOURCE,
            D_TARGET,
            D_JOINT,
            D_XP_YP,
            D_YP,
            D_YF_YP,
        >(source, dest, false);

        let cmi = KsgConditionalMutualInformation::new(&[xp, yf], &yp, k, noise_level);
        Self {
            internal_cmi: cmi,
            metric: MinkowskiP::INF,
            source: source.clone(),
            dest: dest.clone(),
        }
    }

    pub fn with_type(mut self, ksg_type: KsgType) -> Self {
        self.internal_cmi = self.internal_cmi.with_type(ksg_type);
        self
    }

    pub fn with_base(mut self, base: f64) -> Self {
        self.internal_cmi = self.internal_cmi.with_base(base);
        self
    }

    /// Select the Minkowski power `p >= 1` (finite or `+inf`).
    ///
    /// `p = 1`, `2`, `3`, and `+inf` use specialized KD-tree metrics; other
    /// finite values use the scalar runtime KD-tree. Metrics other than `p = 2`
    /// and `p = +inf` always run on the CPU (the dense GPU tier falls back).
    ///
    /// # Panics
    /// Panics if `p` is `NaN`, less than `1`, or negative infinity.
    pub fn with_minkowski_p(self, p: f64) -> Self {
        self.with_metric(MinkowskiP::new(p))
    }

    /// Select a validated metric, canonicalized before use.
    ///
    /// Prefer [`Self::with_minkowski_p`] when starting from a numeric power.
    pub fn with_metric(mut self, metric: MinkowskiP) -> Self {
        let metric = metric.canonicalize();
        self.internal_cmi = self.internal_cmi.with_metric(metric);
        self.metric = metric;
        self
    }

    /// Compatibility shim for the legacy Chebyshev flag (`true = inf`, `false = 2`).
    ///
    /// Prefer [`Self::with_minkowski_p`] for explicit metric selection.
    pub fn with_chebyshev(self, use_chebyshev: bool) -> Self {
        self.with_metric(MinkowskiP::from_chebyshev(use_chebyshev))
    }

    /// Legacy read-only compatibility accessor: whether the selected metric is
    /// Chebyshev (`p = +inf`).
    ///
    /// Derived from the authoritative [`Self::metric`]; use
    /// [`Self::with_chebyshev`] or [`Self::with_minkowski_p`] to change it.
    pub fn use_chebyshev(&self) -> bool {
        self.metric.is_chebyshev()
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> GlobalValue
    for KsgTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
    fn global_value(&self) -> f64 {
        self.internal_cmi.global_value()
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> OptionalLocalValues
    for KsgTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
    fn supports_local(&self) -> bool {
        true
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        self.internal_cmi.local_values_opt()
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> LocalValues
    for KsgTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
    fn local_values(&self) -> Array1<f64> {
        self.internal_cmi.local_values()
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> TransferEntropyEstimator
    for KsgTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
}

/// KSG-based conditional transfer entropy estimator.
///
/// ## Theory
///
/// Conditional transfer entropy is estimated as:
/// $$\mathrm{TE}(X \to Y \mid Z) = \psi(k) + \langle \psi(n_{Y_{\mathrm{past}}, Z_{\mathrm{past}}} + 1) - \psi(n_{Y_{\mathrm{future}}, Y_{\mathrm{past}}, Z_{\mathrm{past}}} + 1) - \psi(n_{X_{\mathrm{past}}, Y_{\mathrm{past}}, Z_{\mathrm{past}}} + 1) \rangle$$
///
/// See the [Conditional TE Guide](crate::guide::cond_te) for conceptual background.
pub struct KsgConditionalTransferEntropy<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> {
    pub internal_cmi: KsgConditionalMutualInformation<
        D_SOURCE,
        D_TARGET,
        D_YP_ZP,
        D_JOINT,
        D_XP_YP_ZP,
        D_YF_YP_ZP,
    >,
    /// Selected Minkowski metric, mirrored in `internal_cmi`.
    pub metric: MinkowskiP,
    /// Raw source series, retained so the estimator can be rebuilt with a
    /// resampled source (see `estimators::stats`).
    pub source: Array2<f64>,
    /// Raw destination series, retained for rebuilds.
    pub dest: Array2<f64>,
    /// Raw conditioning series, retained for rebuilds.
    pub cond: Array2<f64>,
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
>
    KsgConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
    pub fn new(
        source: &Array2<f64>,
        dest: &Array2<f64>,
        cond: &Array2<f64>,
        k: usize,
        noise_level: f64,
    ) -> Self {
        let (yf, yp, xp, zp) = cte_observations_const::<
            f64,
            SRC_HIST,
            DEST_HIST,
            COND_HIST,
            STEP_SIZE,
            D_SOURCE,
            D_TARGET,
            D_COND,
            D_JOINT,
            D_XP_YP_ZP,
            D_YP_ZP,
            D_YF_YP_ZP,
        >(source, dest, cond, false);

        let yp_zp = concatenate(Axis(1), &[yp.view(), zp.view()]).unwrap();

        let cmi = KsgConditionalMutualInformation::new(&[xp, yf], &yp_zp, k, noise_level);
        Self {
            internal_cmi: cmi,
            metric: MinkowskiP::INF,
            source: source.clone(),
            dest: dest.clone(),
            cond: cond.clone(),
        }
    }

    pub fn with_type(mut self, ksg_type: KsgType) -> Self {
        self.internal_cmi = self.internal_cmi.with_type(ksg_type);
        self
    }

    pub fn with_base(mut self, base: f64) -> Self {
        self.internal_cmi = self.internal_cmi.with_base(base);
        self
    }

    /// Select the Minkowski power `p >= 1` (finite or `+inf`).
    ///
    /// `p = 1`, `2`, `3`, and `+inf` use specialized KD-tree metrics; other
    /// finite values use the scalar runtime KD-tree. Metrics other than `p = 2`
    /// and `p = +inf` always run on the CPU (the dense GPU tier falls back).
    ///
    /// # Panics
    /// Panics if `p` is `NaN`, less than `1`, or negative infinity.
    pub fn with_minkowski_p(self, p: f64) -> Self {
        self.with_metric(MinkowskiP::new(p))
    }

    /// Select a validated metric, canonicalized before use.
    ///
    /// Prefer [`Self::with_minkowski_p`] when starting from a numeric power.
    pub fn with_metric(mut self, metric: MinkowskiP) -> Self {
        let metric = metric.canonicalize();
        self.internal_cmi = self.internal_cmi.with_metric(metric);
        self.metric = metric;
        self
    }

    /// Compatibility shim for the legacy Chebyshev flag (`true = inf`, `false = 2`).
    ///
    /// Prefer [`Self::with_minkowski_p`] for explicit metric selection.
    pub fn with_chebyshev(self, use_chebyshev: bool) -> Self {
        self.with_metric(MinkowskiP::from_chebyshev(use_chebyshev))
    }

    /// Legacy read-only compatibility accessor: whether the selected metric is
    /// Chebyshev (`p = +inf`).
    ///
    /// Derived from the authoritative [`Self::metric`]; use
    /// [`Self::with_chebyshev`] or [`Self::with_minkowski_p`] to change it.
    pub fn use_chebyshev(&self) -> bool {
        self.metric.is_chebyshev()
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> GlobalValue
    for KsgConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
    fn global_value(&self) -> f64 {
        self.internal_cmi.global_value()
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> OptionalLocalValues
    for KsgConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
    fn supports_local(&self) -> bool {
        true
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        self.internal_cmi.local_values_opt()
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> LocalValues
    for KsgConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
    fn local_values(&self) -> Array1<f64> {
        self.internal_cmi.local_values()
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> ConditionalTransferEntropyEstimator
    for KsgConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
}

#[cfg(test)]
mod ksg_count_tests {
    #![allow(unused_imports)]
    use super::*;
    use ndarray::array;
    use rstest::rstest;

    /// Independent brute-force count in powered space for the sorted-window
    /// scan; mirrors the metric's own distance/radius helpers.
    fn brute_force_count<const D: usize>(
        points: &[[f64; D]],
        query: &[f64; D],
        eps: f64,
        metric: MinkowskiP,
        exclusive: bool,
    ) -> usize {
        if exclusive && eps <= 0.0 {
            return 0;
        }
        if metric.is_chebyshev() {
            return points
                .iter()
                .filter(|p| {
                    let d = p
                        .iter()
                        .zip(query.iter())
                        .map(|(pi, qi)| (pi - qi).abs())
                        .fold(0.0_f64, f64::max);
                    if exclusive { d < eps } else { d <= eps }
                })
                .count();
        }
        let radius = if exclusive && eps.is_finite() {
            eps.next_down()
        } else {
            eps
        };
        let powered_eps = metric.powered_radius(radius);
        points
            .iter()
            .filter(|p| metric.powered_distance(p, query) <= powered_eps)
            .count()
    }

    fn seeded_points(n: usize, dim: usize, seed: u64, duplicates: bool) -> Array2<f64> {
        use rand::Rng;
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut data = Array2::<f64>::zeros((n, dim));
        for v in data.iter_mut() {
            *v = if duplicates {
                // Coarse grid forces many exact coordinate collisions.
                let r: f64 = rng.gen_range(0.0..10.0);
                (r.floor()) / 4.0
            } else {
                rng.gen_range(-5.0..5.0)
            };
        }
        data
    }

    fn check_sorted_space<const D: usize>(n: usize, seed: u64, duplicates: bool) {
        let data = seeded_points(n, D, seed, duplicates);
        let points = NdDataset::<D>::points_as_vec(data);
        let tree = KdTreeExpfam::<D>::new_from_slice(&points).unwrap();
        let mut scratch = Default::default();

        let metrics = [
            MinkowskiP::ONE,
            MinkowskiP::new(1.5),
            MinkowskiP::TWO,
            MinkowskiP::THREE,
            MinkowskiP::INF,
        ];
        let sorted_spaces: Vec<_> = metrics
            .iter()
            .map(|&metric| (metric, SortedSpace::new(points.clone(), metric)))
            .collect();
        for (i, q) in points.iter().enumerate() {
            let eps = 0.37 + 0.11 * i as f64;
            for (metric, sorted) in &sorted_spaces {
                let metric = *metric;
                for exclusive in [true, false] {
                    let want = brute_force_count(&points, q, eps, metric, exclusive);
                    let got_sorted = sorted.count_within(q, eps, exclusive);
                    assert_eq!(
                        got_sorted, want,
                        "brute mismatch i={i} metric={metric:?} excl={exclusive}"
                    );
                    if metric.is_chebyshev() || metric.is_euclidean() {
                        let use_cheb = metric.is_chebyshev();
                        let got_kiddo = count_neighbors_within(
                            &tree,
                            q,
                            eps,
                            use_cheb,
                            exclusive,
                            &mut scratch,
                        );
                        assert_eq!(
                            got_sorted, got_kiddo,
                            "kiddo mismatch i={i} cheb={use_cheb} excl={exclusive}"
                        );
                    }
                }
            }
        }
    }

    #[rstest]
    fn sorted_space_d1_matches_brute_force_and_kiddo(#[values(true, false)] duplicates: bool) {
        check_sorted_space::<1>(64, 7, duplicates);
    }

    #[rstest]
    fn sorted_space_d3_matches_brute_force_and_kiddo(#[values(true, false)] duplicates: bool) {
        check_sorted_space::<3>(48, 11, duplicates);
    }

    /// Points sitting *exactly* at distance `eps` must move together across the
    /// strict/inclusive boundary — the tie scenario the Python parity suite
    /// stresses, reproduced here at the counting layer.
    #[test]
    fn boundary_ties_flip_only_at_inclusive() {
        let raw = array![[0.0], [0.25], [-0.5], [0.75]];
        let points = NdDataset::<1>::points_as_vec(raw);

        // Query at origin, eps = 0.25: only the self point and +0.25 qualify.
        for metric in [
            MinkowskiP::ONE,
            MinkowskiP::new(1.5),
            MinkowskiP::TWO,
            MinkowskiP::THREE,
            MinkowskiP::INF,
        ] {
            let sorted = SortedSpace::new(points.clone(), metric);
            assert_eq!(sorted.count_within(&[0.0], 0.25, true), 1);
            assert_eq!(sorted.count_within(&[0.0], 0.25, false), 2);
        }
    }

    /// `eps == 0` with inclusive boundaries still counts coincident points
    /// (distance 0 <= 0). Exclusive counts nothing here, while the Type I KSG
    /// zero-radius branch uses the inclusive count for finite integer `p >= 2`
    /// to mirror SciPy's `nextafter(0, -inf)` behavior.
    #[test]
    fn zero_epsilon_counts_coincident_points_when_inclusive() {
        let raw = array![[1.5], [1.5], [1.5], [2.0]];
        let points = NdDataset::<1>::points_as_vec(raw);

        for metric in [
            MinkowskiP::ONE,
            MinkowskiP::new(1.5),
            MinkowskiP::TWO,
            MinkowskiP::THREE,
            MinkowskiP::INF,
        ] {
            let sorted = SortedSpace::new(points.clone(), metric);
            assert_eq!(sorted.count_within(&[1.5], 0.0, true), 0);
            assert_eq!(sorted.count_within(&[1.5], 0.0, false), 3);
        }
    }

    /// When $q_0 = -\varepsilon$ the sum $q_0 + \varepsilon$ cancels to zero,
    /// so a slab built from rounded interval bounds would truncate near zero
    /// and drop neighbours kiddo counts. Radius-slack partitioning must keep
    /// them.
    #[test]
    fn window_survives_catastrophic_cancellation() {
        let raw = array![[-0.1], [1e-300], [5e-17], [0.5]];
        let points = NdDataset::<1>::points_as_vec(raw);

        // Query sits at exactly -eps: the far edge of its ball is ~0.
        // Self and 1e-300 are within rounded distance eps; 5e-17 already
        // lands ~4 ulps above eps after rounding, so it is out for kiddo too.
        for metric in [
            MinkowskiP::ONE,
            MinkowskiP::new(1.5),
            MinkowskiP::TWO,
            MinkowskiP::THREE,
            MinkowskiP::INF,
        ] {
            let sorted = SortedSpace::new(points.clone(), metric);
            assert_eq!(sorted.count_within(&[-0.1], 0.1, false), 2);
            assert_eq!(sorted.count_within(&[-0.1], 0.1, true), 1);
        }
    }

    /// The metric is validated/canonicalized once when the space is built:
    /// `+inf` normalizes to Chebyshev and invalid powers are rejected, so the
    /// per-query scans never re-dispatch or call a validator on corrupted
    /// internal state.
    #[test]
    fn sorted_space_canonicalizes_metric_and_rejects_invalid() {
        let raw = array![[0.0, 0.0], [0.5, -0.25], [1.0, 1.0], [0.0, 0.25]];
        let points = NdDataset::<2>::points_as_vec(raw);
        let chebyshev = SortedSpace::new(points.clone(), MinkowskiP::INF);
        let corrupted_inf =
            SortedSpace::new(points.clone(), MinkowskiP::invalid_for_test(f64::INFINITY));
        assert_eq!(corrupted_inf.metric, MinkowskiP::INF);

        for q in &points {
            for eps in [0.0, 0.25, 0.75] {
                for exclusive in [true, false] {
                    assert_eq!(
                        corrupted_inf.count_within(q, eps, exclusive),
                        chebyshev.count_within(q, eps, exclusive)
                    );
                }
            }
        }

        for bad in [f64::NAN, 0.0, 0.5, 0.999, -1.0, f64::NEG_INFINITY] {
            assert!(
                std::panic::catch_unwind(|| {
                    SortedSpace::new(points.clone(), MinkowskiP::invalid_for_test(bad))
                })
                .is_err(),
                "SortedSpace must reject invalid p={bad}"
            );
        }
    }

    /// The estimator defensively canonicalizes a corrupted public `metric`
    /// field before dispatching the specialized scans.
    #[test]
    fn cmi_canonicalizes_corrupted_metric_field() {
        let x = array![[0.0], [1.0], [2.0], [0.5]];
        let y = array![[0.25], [0.75], [1.5], [2.0]];
        let z = array![[1.0], [0.0], [2.0], [0.5]];
        let make = || {
            KsgConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
                &[x.clone(), y.clone()],
                &z,
                1,
                0.0,
            )
        };

        let normalized = make().with_metric(MinkowskiP::INF);
        let mut corrupted_inf = make();
        corrupted_inf.metric = MinkowskiP::invalid_for_test(f64::INFINITY);
        assert_eq!(corrupted_inf.local_values(), normalized.local_values());

        for bad in [f64::NAN, 0.0, 0.5, -1.0, f64::NEG_INFINITY] {
            let mut corrupted = make();
            corrupted.metric = MinkowskiP::invalid_for_test(bad);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = corrupted.local_values();
                }))
                .is_err(),
                "CMI must reject invalid p={bad}"
            );
        }
    }
}
