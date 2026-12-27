// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::estimators::approaches::common_nd::KdTreeExpfam;
use crate::estimators::approaches::common_nd::dataset::NdDataset;
use crate::estimators::approaches::common_nd::metric::{MinkowskiP, MinkowskiPKind};
use crate::estimators::approaches::common_nd::runtime_tree::{RuntimeKdTree, RuntimeQueryScratch};
#[cfg(feature = "parallel")]
use crate::estimators::parallel::{PARALLEL_MIN_QUERIES, chunked_map};
use kiddo::{Chebyshev, Manhattan, Minkowski, SquaredEuclidean};
use ndarray::{Array2, ArrayView2};
use rand::prelude::*;
use rand_distr::Normal;
use std::num::NonZeroUsize;

/// KSG Mutual Information Estimator Type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KsgType {
    /// Type I (Algorithm 1) uses strict inequality (dist < eps) for neighbor counting in marginal spaces.
    Type1,
    /// Type II (Algorithm 2) uses non-strict inequality (dist <= eps) and a modified formula.
    Type2,
}

/// Add Gaussian noise to a 2D array.
///
/// The noise exists only to break degenerate ties in neighbour distances, so
/// cryptographic-quality entropy is wasted cost: a per-call seeded [`SmallRng`]
/// avoids ThreadRng's periodic OsRng reseeds, which profiler scans showed
/// dominating KSG-family estimates at $N \geq 10^4$ (up to two thirds of wall
/// time on pure entropy workloads).
pub fn add_noise(mut data: Array2<f64>, noise_level: f64) -> Array2<f64> {
    if noise_level <= 0.0 {
        return data;
    }
    let mut rng = SmallRng::from_rng(thread_rng()).expect("system RNG unavailable");
    let normal = Normal::new(0.0, noise_level).unwrap();
    for x in data.iter_mut() {
        *x += normal.sample(&mut rng);
    }
    data
}

/// Compute the volume of the unit $m$-ball in $R^m$ with radius $r$.
/// This matches Python's `unit_ball_volume(d, r=r, p=p)`.
/// For KL entropy, Python uses $r=1/2$, which gives:
/// - For $p=∞$: $c_d = 1$ (since $(2r)^d = 1$ when $r=1/2$)
/// - For $p=2$: $c_d = π^{d/2} / (Γ(1+d/2) 2^d)$
pub fn unit_ball_volume(m: usize, p: f64) -> f64 {
    unit_ball_volume_with_radius(m, p, 1.0)
}

/// Compute the unit ball volume with a specific radius $r$.
/// This matches Python's `unit_ball_volume(d, r=r, p=p)`.
pub fn unit_ball_volume_with_radius(m: usize, p: f64, r: f64) -> f64 {
    if p.is_infinite() {
        return unit_ball_volume_chebyshev_with_radius(m, r);
    }
    if p == 2.0 {
        use statrs::function::gamma::gamma;
        let m_f = m as f64;
        let numerator = std::f64::consts::PI.powf(m_f / 2.0) * r.powf(m_f);
        let denom = gamma(m_f / 2.0 + 1.0);
        numerator / denom
    } else {
        use statrs::function::gamma::gamma;
        let m_f = m as f64;
        let numerator = (2.0 * r * gamma(1.0 + 1.0 / p)).powf(m_f);
        let denom = gamma(1.0 + m_f / p);
        numerator / denom
    }
}

/// Compute the volume of the unit $m$-ball in $R^m$ under $L_{∞}$ norm with radius $r$.
/// $V_m = (2r)^m$
pub fn unit_ball_volume_chebyshev(m: usize) -> f64 {
    unit_ball_volume_chebyshev_with_radius(m, 1.0)
}

/// Compute the volume of the unit $m$-ball in $R^m$ under $L_{∞}$ norm with radius $r$.
/// $V_m = (2r)^m$
/// For KL entropy ($r=1/2$), this gives $c_d = 1$
pub fn unit_ball_volume_chebyshev_with_radius(m: usize, r: f64) -> f64 {
    (2.0 * r).powf(m as f64)
}

/// Convert an ArrayView2<f64> with exactly K columns into Vec<[f64; K]> points.
fn to_points<const K: usize>(data: ArrayView2<'_, f64>) -> Vec<[f64; K]> {
    assert!(data.ncols() == K, "data.ncols() must equal K");
    let n = data.nrows();
    let mut points: Vec<[f64; K]> = Vec::with_capacity(n);
    if let Some(slice) = data.as_slice() {
        for chunk in slice.chunks_exact(K) {
            let mut p = [0.0; K];
            p.copy_from_slice(&chunk[..K]);
            points.push(p);
        }
    } else {
        for r in 0..n {
            let mut p = [0.0; K];
            for c in 0..K {
                p[c] = data[(r, c)];
            }
            points.push(p);
        }
    }
    points
}

/// Query a runtime tree for k-th-neighbour radii; `at_points = None` excludes
/// self (querying `k+1` including self), `Some(q)` is a cross query.
fn radii_from_runtime<const K: usize>(
    tree: &RuntimeKdTree<K>,
    points: &[[f64; K]],
    k: usize,
    at_points: Option<&[[f64; K]]>,
) -> Vec<f64> {
    if let Some(target_points) = at_points {
        let mut radii = Vec::with_capacity(target_points.len());
        let mut scratch = RuntimeQueryScratch::with_capacity(k);
        for p in target_points {
            radii.push(
                tree.kth_neighbor_radius_with_scratch(p, k, &mut scratch)
                    .unwrap_or(f64::INFINITY),
            );
        }
        radii
    } else {
        let mut radii = Vec::with_capacity(points.len());
        let mut scratch = RuntimeQueryScratch::with_capacity(k + 1);
        for p in points {
            radii.push(
                tree.kth_neighbor_radius_with_scratch(p, k + 1, &mut scratch)
                    .unwrap_or(f64::INFINITY),
            );
        }
        radii
    }
}

/// Compute k-th-neighbour radii for every point of `points` against itself
/// (self excluded), using `metric`.
///
/// This is the shared joint-space epsilon helper for KSG MI/CMI: specialized
/// metrics use kiddo (with the optional rayon query split), arbitrary finite
/// `p` uses the runtime KD-tree.
pub(crate) fn kth_neighbor_radii_points<const K: usize>(
    points: &[[f64; K]],
    k: usize,
    metric: MinkowskiP,
) -> Vec<f64> {
    let metric = metric.canonicalize();
    if points.is_empty() {
        return Vec::new();
    }
    if k == 0 || k >= points.len() {
        return vec![f64::INFINITY; points.len()];
    }

    macro_rules! with_kiddo {
        ($metric_ty:ty, |$dist:ident| $root:expr) => {{
            let tree: KdTreeExpfam<K> = KdTreeExpfam::<K>::new_from_slice(points).unwrap();
            let max_qty = NonZeroUsize::new(k + 1).unwrap();
            #[cfg_attr(not(feature = "parallel"), allow(unused_labels))]
            let radii: Vec<f64> = 'radii: {
                #[cfg(feature = "parallel")]
                if points.len() >= PARALLEL_MIN_QUERIES && rayon::current_num_threads() > 1 {
                    break 'radii chunked_map(
                        points.len(),
                        || tree.create_scratch::<$metric_ty>(),
                        |scratch, i| {
                            let neighbors = tree
                                .query(&points[i])
                                .nearest_n::<$metric_ty>(max_qty)
                                .with_scratch(scratch)
                                .execute();
                            let $dist = neighbors[k].distance;
                            $root
                        },
                    );
                }
                let mut scratch = tree.create_scratch::<$metric_ty>();
                let mut radii = Vec::with_capacity(points.len());
                for point in points {
                    let neighbors = tree
                        .query(point)
                        .nearest_n::<$metric_ty>(max_qty)
                        .with_scratch(&mut scratch)
                        .execute();
                    let $dist = neighbors[k].distance;
                    radii.push($root);
                }
                radii
            };
            radii
        }};
    }

    match metric.kind() {
        MinkowskiPKind::One => with_kiddo!(Manhattan<f64>, |d| d),
        MinkowskiPKind::Two => with_kiddo!(SquaredEuclidean<f64>, |d| d.sqrt()),
        MinkowskiPKind::Three => with_kiddo!(Minkowski<3, f64>, |d| d.powf(1.0 / 3.0)),
        MinkowskiPKind::Inf => with_kiddo!(Chebyshev<f64>, |d| d),
        MinkowskiPKind::General(_) => {
            let tree = RuntimeKdTree::new(points, metric);
            #[cfg_attr(not(feature = "parallel"), allow(unused_labels))]
            let radii: Vec<f64> = 'radii: {
                #[cfg(feature = "parallel")]
                if points.len() >= PARALLEL_MIN_QUERIES && rayon::current_num_threads() > 1 {
                    break 'radii chunked_map(
                        points.len(),
                        || RuntimeQueryScratch::with_capacity(k + 1),
                        |scratch, i| {
                            tree.kth_neighbor_radius_with_scratch(&points[i], k + 1, scratch)
                                .unwrap_or(f64::INFINITY)
                        },
                    );
                }
                let mut scratch = RuntimeQueryScratch::with_capacity(k + 1);
                let mut radii = Vec::with_capacity(points.len());
                for point in points {
                    radii.push(
                        tree.kth_neighbor_radius_with_scratch(point, k + 1, &mut scratch)
                            .unwrap_or(f64::INFINITY),
                    );
                }
                radii
            };
            radii
        }
    }
}

/// Compute kNN radii using specified metric.
///
/// If `at` is None, it computes distances within the same dataset `data` (excluding self).
/// If `at` is Some(target), it computes distances from points in `target` to their k-th neighbors in `data`.
///
/// `allow_gpu` opts into the dense GPU tier; with `false` (e.g. an estimator
/// with `force_cpu` set), or without the `gpu` feature / a usable adapter /
/// above the size gate, this is the plain kiddo path.
#[cfg_attr(not(feature = "gpu"), allow(unused_variables))]
pub(crate) fn knn_radii_at_with_metric<const K: usize>(
    data: ArrayView2<'_, f64>,
    k: usize,
    at: Option<ArrayView2<'_, f64>>,
    metric: MinkowskiP,
    allow_gpu: bool,
) -> Vec<f64> {
    let metric = metric.canonicalize();
    assert!(k >= 1, "k must be >= 1");
    assert!(data.ncols() == K, "data.ncols() must equal K");
    let n = data.nrows();
    if at.is_none() {
        if n == 0 {
            return Vec::new();
        }
        assert!(
            k < n,
            "k must be <= N-1 when querying within the same dataset"
        );
    } else {
        // Cross queries do not exclude self and may have more query points
        // than reference points, but the k-th neighbor must exist in the
        // reference tree (mirrors Python's `if k > N: raise ValueError`).
        assert!(
            k <= n,
            "k must be <= N when querying an external/reference dataset"
        );
    }

    // Dense O(N²) tier: above the expfam gate the pairwise scan beats kiddo's
    // irregular traversal. Only p = 2 / inf have shader support; any other
    // metric or ineligibility falls through to the CPU path.
    #[cfg(feature = "gpu")]
    if allow_gpu
        && metric.gpu_supported()
        && let Some(radii) = super::expfam_gpu::knn_radii_gpu::<K>(data, k, at, metric)
    {
        return radii;
    }

    let points = to_points::<K>(data);
    let at_points = match at {
        Some(target_data) => {
            assert!(target_data.ncols() == K, "target_data.ncols() must equal K");
            Some(to_points::<K>(target_data))
        }
        None => None,
    };
    if let MinkowskiPKind::General(_) = metric.kind() {
        let tree = RuntimeKdTree::new(&points, metric);
        return radii_from_runtime(&tree, &points, k, at_points.as_deref());
    }
    let tree: KdTreeExpfam<K> = KdTreeExpfam::<K>::new_from_slice(&points).unwrap();
    radii_from_tree(&tree, &points, k, at_points.as_deref(), metric)
}

/// Like [`knn_radii_at_with_metric`], but takes a [`NdDataset`] whose kd-tree is
/// already built and reuses it.
///
/// This is the hot path for the expfam estimators: materialising points and
/// rebuilding the tree on every call is pure overhead because each estimator
/// already owns its dataset and tree. `at = None` queries the dataset against
/// itself (excluding self); `at = Some(q)` queries `q`'s points against
/// `data`'s tree.
#[cfg_attr(not(feature = "gpu"), allow(unused_variables))]
pub(crate) fn knn_radii_at_dataset<const K: usize>(
    data: &NdDataset<K>,
    k: usize,
    at: Option<&NdDataset<K>>,
    metric: MinkowskiP,
    allow_gpu: bool,
) -> Vec<f64> {
    let metric = metric.canonicalize();
    assert!(k >= 1, "k must be >= 1");
    if at.is_none() {
        if data.n == 0 {
            return Vec::new();
        }
        assert!(
            k < data.n,
            "k must be <= N-1 when querying within the same dataset"
        );
    } else {
        // The k-th neighbor must exist in the reference tree `data`.
        assert!(
            k <= data.n,
            "k must be <= N when querying an external/reference dataset"
        );
    }

    // Dense O(N²) tier: above the expfam gate the pairwise scan beats kiddo's
    // irregular traversal. Only p = 2 / inf have shader support; any other
    // metric or ineligibility falls through to the CPU path.
    #[cfg(feature = "gpu")]
    if allow_gpu
        && metric.gpu_supported()
        && let Some(radii) =
            super::expfam_gpu::knn_radii_gpu::<K>(data.view(), k, at.map(|q| q.view()), metric)
    {
        return radii;
    }

    if let MinkowskiPKind::General(_) = metric.kind() {
        let tree = data.runtime_tree_for(metric);
        return radii_from_runtime(&tree, &data.points, k, at.map(|q| q.points.as_slice()));
    }
    radii_from_tree(
        &data.tree,
        &data.points,
        k,
        at.map(|q| q.points.as_slice()),
        metric,
    )
}

/// k-th-neighbour radii answered by an existing kiddo tree.
///
/// `points` are the tree's own points (self-queries); `at_points`, when given,
/// is the query cloud for a cross query. Keeping this separate lets both the
/// view-based and the [`NdDataset`]-based entry points share one implementation
/// without rebuilding a tree.
fn radii_from_tree<const K: usize>(
    tree: &KdTreeExpfam<K>,
    points: &[[f64; K]],
    k: usize,
    at_points: Option<&[[f64; K]]>,
    metric: MinkowskiP,
) -> Vec<f64> {
    let metric = metric.canonicalize();
    macro_rules! with_kiddo {
        ($metric_ty:ty, |$dist:ident| $root:expr) => {{
            let convert = |$dist: f64| $root;
            if let Some(target_points) = at_points {
                let m = target_points.len();
                let mut radii = Vec::with_capacity(m);
                let qty = NonZeroUsize::new(k).unwrap();
                let mut scratch = tree.create_scratch::<$metric_ty>();
                for p in target_points.iter() {
                    let neigh = tree
                        .query(p)
                        .nearest_n::<$metric_ty>(qty)
                        .with_scratch(&mut scratch)
                        .execute();
                    radii.push(convert(neigh[k - 1].distance));
                }
                radii
            } else {
                let mut radii = Vec::with_capacity(points.len());
                let max_qty = NonZeroUsize::new(k + 1).unwrap();
                let mut scratch = tree.create_scratch::<$metric_ty>();
                for p in points.iter() {
                    let neigh = tree
                        .query(p)
                        .nearest_n::<$metric_ty>(max_qty)
                        .with_scratch(&mut scratch)
                        .execute();
                    radii.push(convert(neigh[k].distance));
                }
                radii
            }
        }};
    }

    match metric.kind() {
        MinkowskiPKind::One => with_kiddo!(Manhattan<f64>, |d| d),
        MinkowskiPKind::Two => with_kiddo!(SquaredEuclidean<f64>, |d| d.sqrt()),
        MinkowskiPKind::Three => with_kiddo!(Minkowski<3, f64>, |d| d.powf(1.0 / 3.0)),
        MinkowskiPKind::Inf => with_kiddo!(Chebyshev<f64>, |d| d),
        MinkowskiPKind::General(_) => {
            let runtime = RuntimeKdTree::new(points, metric);
            radii_from_runtime(&runtime, points, k, at_points)
        }
    }
}

/// Compute kNN radii (Euclidean distances to the k-th nearest neighbor).
pub(crate) fn knn_radii_at<const K: usize>(
    data: ArrayView2<'_, f64>,
    k: usize,
    at: Option<ArrayView2<'_, f64>>,
    allow_gpu: bool,
) -> Vec<f64> {
    knn_radii_at_with_metric::<K>(data, k, at, MinkowskiP::TWO, allow_gpu)
}

/// Compute kNN radii using Chebyshev metric.
pub(crate) fn knn_radii_at_chebyshev<const K: usize>(
    data: ArrayView2<'_, f64>,
    k: usize,
    at: Option<ArrayView2<'_, f64>>,
    allow_gpu: bool,
) -> Vec<f64> {
    knn_radii_at_with_metric::<K>(data, k, at, MinkowskiP::INF, allow_gpu)
}

/// Compute kNN radii (Euclidean distances to the k-th nearest neighbor), excluding self.
pub fn knn_radii<const K: usize>(data: ArrayView2<'_, f64>, k: usize) -> Vec<f64> {
    knn_radii_at::<K>(data, k, None, true)
}

/// Compute kNN radii (Chebyshev distances to the k-th nearest neighbor), excluding self.
pub fn knn_radii_chebyshev<const K: usize>(data: ArrayView2<'_, f64>, k: usize) -> Vec<f64> {
    knn_radii_at_chebyshev::<K>(data, k, None, true)
}

/// Compute common components used by exponential-family kNN estimators for a
/// chosen metric and ball radius.
fn common_components_from_radii<const K: usize>(
    metric: MinkowskiP,
    radius: f64,
    rho_k: Vec<f64>,
    n: usize,
) -> (f64, Vec<f64>, usize, usize) {
    let metric = metric.canonicalize();
    let v_m = unit_ball_volume_with_radius(K, metric.p(), radius);
    (v_m, rho_k, n, K)
}

/// Metric-aware view-based common entropy components (`r = 1`).
pub(crate) fn calculate_common_entropy_components_at_with_metric<const K: usize>(
    data: ArrayView2<'_, f64>,
    k: usize,
    at: Option<ArrayView2<'_, f64>>,
    metric: MinkowskiP,
    allow_gpu: bool,
) -> (f64, Vec<f64>, usize, usize) {
    let rho_k = knn_radii_at_with_metric::<K>(data, k, at, metric, allow_gpu);
    let n = data.nrows();
    common_components_from_radii::<K>(metric, 1.0, rho_k, n)
}

/// Compute common components used by exponential-family kNN estimators.
/// This is the standard version (r=1, Euclidean) used by Rényi and Tsallis entropy.
/// Mirrors Python calculate_common_entropy_components. Kept as the view-based
/// reference (tests/parity); the estimators use
/// [`calculate_common_entropy_components_at_dataset_with_metric`].
#[allow(dead_code)]
pub(crate) fn calculate_common_entropy_components_at<const K: usize>(
    data: ArrayView2<'_, f64>,
    k: usize,
    at: Option<ArrayView2<'_, f64>>,
    allow_gpu: bool,
) -> (f64, Vec<f64>, usize, usize) {
    calculate_common_entropy_components_at_with_metric::<K>(data, k, at, MinkowskiP::TWO, allow_gpu)
}

/// Compute common components used by exponential-family kNN estimators using Chebyshev metric.
/// This is the standard version (r=1) used by Rényi and Tsallis entropy.
#[allow(dead_code)]
pub(crate) fn calculate_common_entropy_components_at_chebyshev<const K: usize>(
    data: ArrayView2<'_, f64>,
    k: usize,
    at: Option<ArrayView2<'_, f64>>,
    allow_gpu: bool,
) -> (f64, Vec<f64>, usize, usize) {
    calculate_common_entropy_components_at_with_metric::<K>(data, k, at, MinkowskiP::INF, allow_gpu)
}

/// Dataset-reusing metric-aware variant of the common entropy components
/// (`r = 1`).
pub(crate) fn calculate_common_entropy_components_at_dataset_with_metric<const K: usize>(
    data: &NdDataset<K>,
    k: usize,
    at: Option<&NdDataset<K>>,
    metric: MinkowskiP,
    allow_gpu: bool,
) -> (f64, Vec<f64>, usize, usize) {
    let rho_k = knn_radii_at_dataset::<K>(data, k, at, metric, allow_gpu);
    common_components_from_radii::<K>(metric, 1.0, rho_k, data.n)
}

/// Dataset-reusing variant (`r=1`, Euclidean) of the common entropy components.
#[allow(dead_code)]
pub(crate) fn calculate_common_entropy_components_at_dataset<const K: usize>(
    data: &NdDataset<K>,
    k: usize,
    at: Option<&NdDataset<K>>,
    allow_gpu: bool,
) -> (f64, Vec<f64>, usize, usize) {
    calculate_common_entropy_components_at_dataset_with_metric::<K>(
        data,
        k,
        at,
        MinkowskiP::TWO,
        allow_gpu,
    )
}

/// Metric-aware dataset-reusing variant of the KL entropy components
/// (`r = 1/2`).
pub(crate) fn calculate_common_entropy_components_at_kl_dataset_with_metric<const K: usize>(
    data: &NdDataset<K>,
    k: usize,
    at: Option<&NdDataset<K>>,
    metric: MinkowskiP,
    allow_gpu: bool,
) -> (f64, Vec<f64>, usize, usize) {
    let rho_k = knn_radii_at_dataset::<K>(data, k, at, metric, allow_gpu);
    common_components_from_radii::<K>(metric, 0.5, rho_k, data.n)
}

/// Dataset-reusing variant of the KL entropy components (r=1/2, Euclidean).
#[allow(dead_code)]
pub(crate) fn calculate_common_entropy_components_at_kl_dataset<const K: usize>(
    data: &NdDataset<K>,
    k: usize,
    at: Option<&NdDataset<K>>,
    allow_gpu: bool,
) -> (f64, Vec<f64>, usize, usize) {
    calculate_common_entropy_components_at_kl_dataset_with_metric::<K>(
        data,
        k,
        at,
        MinkowskiP::TWO,
        allow_gpu,
    )
}

/// Dataset-reusing variant of the KL entropy components (r=1/2, Chebyshev).
#[allow(dead_code)]
pub(crate) fn calculate_common_entropy_components_at_chebyshev_kl_dataset<const K: usize>(
    data: &NdDataset<K>,
    k: usize,
    at: Option<&NdDataset<K>>,
    allow_gpu: bool,
) -> (f64, Vec<f64>, usize, usize) {
    calculate_common_entropy_components_at_kl_dataset_with_metric::<K>(
        data,
        k,
        at,
        MinkowskiP::INF,
        allow_gpu,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{Array2, array};
    use rstest::rstest;

    /// Compute common components used by exponential-family kNN estimators for self-evaluation.
    pub(crate) fn calculate_common_entropy_components<const K: usize>(
        data: ArrayView2<'_, f64>,
        k: usize,
    ) -> (f64, Vec<f64>, usize, usize) {
        calculate_common_entropy_components_at::<K>(data, k, None, true)
    }

    #[test]
    fn test_add_noise_basic() {
        let data: Array2<f64> = array![[1.0, 2.0], [3.0, 4.0]];
        let noisy = add_noise(data.clone(), 0.1);

        // Should be different (unless very unlikely same noise)
        assert!(noisy != data);

        // With zero noise should be identical
        let no_noise = add_noise(data.clone(), 0.0);
        assert_eq!(no_noise, data);
    }

    #[rstest]
    #[case(1, 2.0, 2.0)]
    #[case(2, 2.0, std::f64::consts::PI)]
    #[case(3, 2.0, 4.0 * std::f64::consts::PI / 3.0)]
    #[case(2, f64::INFINITY, 4.0)]
    #[case(2, 1.0, 2.0)]
    #[case(3, f64::INFINITY, 8.0)] // (2*1)^3 = 8
    #[case(3, 1.0, 4.0 / 3.0)] // (2^3 * gamma(2)^3) / gamma(4) = 8 * 1 / 6 = 1.333...
    fn unit_ball_volume_known_values(#[case] d: usize, #[case] p: f64, #[case] expected: f64) {
        assert_abs_diff_eq!(unit_ball_volume(d, p), expected, epsilon = 1e-12);
    }

    #[test]
    fn knn_radii_1d_simple_cases() {
        // [[1.0], [2.0]] with k=1 -> [1.0, 1.0]
        let d2: Array2<f64> = array![[1.0], [2.0]];
        let r = knn_radii::<1>(d2.view(), 1);
        assert_abs_diff_eq!(r[0], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r[1], 1.0, epsilon = 1e-12);

        // [[1.0],[2.0],[3.0]] with k=1 -> [1.0, 1.0, 1.0]
        let d3: Array2<f64> = array![[1.0], [2.0], [3.0]];
        let r = knn_radii::<1>(d3.view(), 1);
        assert_eq!(r.len(), 3);
        for v in r {
            assert_abs_diff_eq!(v, 1.0, epsilon = 1e-12);
        }

        // k=2 -> [2.0, 1.0, 2.0]
        let d3: Array2<f64> = array![[1.0], [2.0], [3.0]];
        let r = knn_radii::<1>(d3.view(), 2);
        assert_abs_diff_eq!(r[0], 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r[1], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r[2], 2.0, epsilon = 1e-12);
    }

    #[test]
    #[should_panic]
    fn knn_radii_panics_when_k_too_large() {
        let d: Array2<f64> = array![[1.0], [2.0], [3.0]];
        // Here N=3, but k must be <= N-1 when querying within same dataset
        let _ = knn_radii::<1>(d.view(), 3);
    }

    #[test]
    fn calculate_common_entropy_components_matches_python_cases() {
        // Case: ([[1.0],[2.0]], k=1) -> V_m=2.0, rho_k=[1,1], N=2, m=1
        let d: Array2<f64> = array![[1.0], [2.0]];
        let (v_m, rho_k, n, m) = calculate_common_entropy_components::<1>(d.view(), 1);
        assert_abs_diff_eq!(v_m, 2.0, epsilon = 1e-12);
        assert_eq!(n, 2);
        assert_eq!(m, 1);
        assert_eq!(rho_k.len(), 2);
        assert_abs_diff_eq!(rho_k[0], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(rho_k[1], 1.0, epsilon = 1e-12);

        // Case: ([[1.0],[2.0],[3.0]], k=1) -> V_m=2.0, rho_k=[1,1,1], N=3, m=1
        let d: Array2<f64> = array![[1.0], [2.0], [3.0]];
        let (v_m, rho_k, n, m) = calculate_common_entropy_components::<1>(d.view(), 1);
        assert_abs_diff_eq!(v_m, 2.0, epsilon = 1e-12);
        assert_eq!(n, 3);
        assert_eq!(m, 1);
        assert_eq!(rho_k.len(), 3);
        for v in rho_k {
            assert_abs_diff_eq!(v, 1.0, epsilon = 1e-12);
        }

        // Case: ([[1.0],[2.0],[3.0]], k=2) -> rho_k=[2,1,2]
        let d: Array2<f64> = array![[1.0], [2.0], [3.0]];
        let (_v_m, rho_k, _n, _m) = calculate_common_entropy_components::<1>(d.view(), 2);
        assert_abs_diff_eq!(rho_k[0], 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(rho_k[1], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(rho_k[2], 2.0, epsilon = 1e-12);

        // Case: ([[1.0,2.0],[2.0,3.0]], k=1) -> V_m=pi, rho_k=[sqrt(2), sqrt(2)], N=2, m=2
        let d: Array2<f64> = array![[1.0, 2.0], [2.0, 3.0]];
        let (v_m, rho_k, n, m) = calculate_common_entropy_components::<2>(d.view(), 1);
        assert_abs_diff_eq!(v_m, std::f64::consts::PI, epsilon = 1e-12);
        assert_eq!(n, 2);
        assert_eq!(m, 2);
        assert_eq!(rho_k.len(), 2);
        let s2 = 2.0_f64.sqrt();
        assert_abs_diff_eq!(rho_k[0], s2, epsilon = 1e-12);
        assert_abs_diff_eq!(rho_k[1], s2, epsilon = 1e-12);

        // Case: ([[1.0,2.0,3.0],[2.0,3.0,4.0]], k=1) -> V_m≈4.188790, rho_k=[sqrt(3), sqrt(3)], N=2, m=3
        let d: Array2<f64> = array![[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]];
        let (v_m, rho_k, n, m) = calculate_common_entropy_components::<3>(d.view(), 1);
        assert_abs_diff_eq!(v_m, 4.0 * std::f64::consts::PI / 3.0, epsilon = 1e-6);
        assert_eq!(n, 2);
        assert_eq!(m, 3);
        assert_eq!(rho_k.len(), 2);
        let s3 = 3.0_f64.sqrt();
        assert_abs_diff_eq!(rho_k[0], s3, epsilon = 1e-12);
        assert_abs_diff_eq!(rho_k[1], s3, epsilon = 1e-12);
    }

    #[test]
    fn calculate_common_entropy_components_panics_when_k_too_large() {
        // ([[0.0]], 1) -> k too large because N-1 = 0
        let d: Array2<f64> = array![[0.0]];
        assert!(
            std::panic::catch_unwind(|| {
                let _ = calculate_common_entropy_components::<1>(d.view(), 1);
            })
            .is_err()
        );

        // ([[1.0],[2.0],[3.0]], 3) and 4
        let d: Array2<f64> = array![[1.0], [2.0], [3.0]];
        assert!(
            std::panic::catch_unwind(|| {
                let _ = calculate_common_entropy_components::<1>(d.view(), 3);
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                let _ = calculate_common_entropy_components::<1>(d.view(), 4);
            })
            .is_err()
        );

        // ([[1.0,2.0,3.0],[2.0,3.0,4.0]], 3)
        let d: Array2<f64> = array![[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]];
        assert!(
            std::panic::catch_unwind(|| {
                let _ = calculate_common_entropy_components::<3>(d.view(), 3);
            })
            .is_err()
        );
    }
}
