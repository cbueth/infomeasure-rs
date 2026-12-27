// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use kiddo::{
    Chebyshev, Donnelly, KdTree as KiddoKdTree, Manhattan, Minkowski, SquaredEuclidean, VecOfArenas,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, RwLock};

use super::metric::{MinkowskiP, MinkowskiPKind};
use super::runtime_tree::{RuntimeKdTree, RuntimeQueryScratch};

/// KD-tree type for expfam estimators (nearest_n-heavy, k=3-10, tight queries).
///
/// - `Donnelly<3>`: cache-optimised stem traversal with block height 3,
///   matching CPU cache line width for `f64` on 64-byte lines (per kiddo maintainer).
/// - `VecOfArenas`: byte-arena packed leaves, optimal for immutable read-only queries
/// - `u32` item type: auto-generated index, sufficient for up to ~4B points
pub(crate) type KdTreeExpfam<const K: usize> =
    KiddoKdTree<f64, u32, Donnelly<3>, VecOfArenas<f64, u32, K, 32>, K, 32>;

/// KD-tree type for kernel estimators (wide-radius `within` queries).
///
/// - `Donnelly<8>`: fewer tree levels, important for Gaussian/box kernels
///   that visit many leaves per query
/// - `VecOfArenas`: byte-arena packed leaves, optimal for immutable read-only queries
pub(crate) type KdTreeKernel<const K: usize> =
    KiddoKdTree<f64, u32, Donnelly<8>, VecOfArenas<f64, u32, K, 32>, K, 32>;

/// Shared N-D dataset container with KD-tree for fast neighbor queries.
///
/// This struct provides efficient nearest neighbor queries using a KD-tree
/// structure. It supports multiple distance metrics (Euclidean, Manhattan,
/// and general Minkowski) and is optimized for high-dimensional data.
///
/// # Type Parameters
/// * `K` - The dimensionality of the data points
///
/// # Fields
/// * `points` - Vector of data points in fixed-size array format
/// * `n` - Number of points in the dataset
/// * `tree` - KD-tree for fast spatial queries
pub struct NdDataset<const K: usize> {
    pub points: Vec<[f64; K]>,
    pub n: usize,
    pub tree: KdTreeExpfam<K>,
    /// Lazily built runtime KD-trees keyed by the metric power bits, used for
    /// arbitrary finite `p` that has no specialized kiddo metric.
    runtime_trees: RwLock<HashMap<u64, Arc<RuntimeKdTree<K>>>>,
}

impl<const K: usize> NdDataset<K> {
    /// Create an NdDataset from a vector of points.
    ///
    /// This is the most direct constructor that builds the KD-tree
    /// from the provided point data.
    ///
    /// # Arguments
    /// * `points` - Vector of fixed-size data points
    pub fn from_points(points: Vec<[f64; K]>) -> Self {
        let n = points.len();
        let tree = KdTreeExpfam::<K>::new_from_slice(&points).unwrap();
        Self {
            points,
            n,
            tree,
            runtime_trees: RwLock::new(HashMap::new()),
        }
    }

    /// Create an NdDataset from a 2D ndarray.
    ///
    /// # Arguments
    /// * `data` - 2D array where rows are samples and columns are dimensions
    ///
    /// # Panics
    /// Panics if the number of columns doesn't match the template parameter K
    pub fn from_array2(data: Array2<f64>) -> Self {
        assert!(
            data.ncols() == K,
            "data.ncols() must equal K, but got {} vs. {}",
            data.ncols(),
            K
        );
        let points = Self::convert_to_points(data.view());
        Self::from_points(points)
    }

    /// Create a 1D NdDataset from a 1D ndarray.
    ///
    /// Convenience constructor for 1-dimensional data that reshapes
    /// the input into a 2D array with a single column.
    ///
    /// # Arguments
    /// * `data` - 1D array of data points
    ///
    /// # Returns
    /// NdDataset<1> containing the reshaped data
    pub fn from_array1(data: Array1<f64>) -> NdDataset<1> {
        let n = data.len();
        let a2 = data.into_shape_with_order((n, 1)).expect("reshape 1d->2d");
        NdDataset::<1>::from_array2(a2)
    }

    /// Return a view of the dataset as a 2D array (samples x dimensions)
    pub fn view(&self) -> ArrayView2<'_, f64> {
        unsafe { ArrayView2::from_shape_ptr((self.n, K), self.points.as_ptr() as *const f64) }
    }

    /// Convert a 2D array view to a vector of fixed-size points.
    ///
    /// This function efficiently converts ndarray data to the format expected
    /// by the KD-tree, using fast memory operations when possible.
    ///
    /// # Arguments
    /// * `data` - 2D array view where rows are samples and columns are dimensions
    ///
    /// # Returns
    /// Vector of [f64; K] points suitable for KD-tree construction
    fn convert_to_points(data: ArrayView2<'_, f64>) -> Vec<[f64; K]> {
        let n = data.nrows();
        assert_eq!(data.ncols(), K);
        let mut points: Vec<[f64; K]> = Vec::with_capacity(n);
        if let Some(slice) = data.as_slice() {
            // Fast path: use memory operations when data is contiguous
            for chunk in slice.chunks_exact(K) {
                let mut p = [0.0; K];
                p.copy_from_slice(&chunk[..K]);
                points.push(p);
            }
        } else {
            // Slow path: handle non-contiguous memory layouts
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

    /// Euclidean metric (p=2): distance to k-th neighbor per point (self-excluded)
    pub fn kth_neighbor_radii_euclidean(&self, k: usize) -> Vec<f64> {
        assert!(k >= 1);
        if self.n == 0 {
            return Vec::new();
        }
        assert!(k < self.n, "k must be <= N-1 for self-queries");

        let mut radii = Vec::with_capacity(self.n);
        let max_qty = NonZeroUsize::new(k + 1).unwrap();
        let mut scratch = self.tree.create_scratch::<SquaredEuclidean<f64>>();
        for p in self.points.iter() {
            let neigh = self
                .tree
                .query(p)
                .nearest_n::<SquaredEuclidean<f64>>(max_qty)
                .with_scratch(&mut scratch)
                .execute();
            radii.push(neigh[k].distance.sqrt());
        }
        radii
    }

    /// Manhattan metric (p=1): distance to k-th neighbor per point (self-excluded)
    pub fn kth_neighbor_radii_manhattan(&self, k: usize) -> Vec<f64> {
        assert!(k >= 1);
        if self.n == 0 {
            return Vec::new();
        }
        assert!(k < self.n, "k must be <= N-1 for self-queries");

        let mut radii = Vec::with_capacity(self.n);
        let max_qty = NonZeroUsize::new(k + 1).unwrap();
        let mut scratch = self.tree.create_scratch::<Manhattan<f64>>();
        for p in self.points.iter() {
            let neigh = self
                .tree
                .query(p)
                .nearest_n::<Manhattan<f64>>(max_qty)
                .with_scratch(&mut scratch)
                .execute();
            radii.push(neigh[k].distance);
        }
        radii
    }

    /// Return (or lazily build and cache) the runtime KD-tree for `metric`.
    pub(crate) fn runtime_tree_for(&self, metric: MinkowskiP) -> Arc<RuntimeKdTree<K>> {
        let metric = metric.canonicalize();
        let key = metric.p().to_bits();
        if let Some(tree) = self
            .runtime_trees
            .read()
            .expect("runtime tree cache poisoned")
            .get(&key)
            .cloned()
        {
            return tree;
        }
        let tree = Arc::new(RuntimeKdTree::new(&self.points, metric));
        self.runtime_trees
            .write()
            .expect("runtime tree cache poisoned")
            .insert(key, Arc::clone(&tree));
        tree
    }

    /// Cubic Minkowski metric (p=3): distance to k-th neighbor per point (self-excluded).
    pub fn kth_neighbor_radii_three(&self, k: usize) -> Vec<f64> {
        assert!(k >= 1);
        if self.n == 0 {
            return Vec::new();
        }
        assert!(k < self.n, "k must be <= N-1 for self-queries");

        let mut radii = Vec::with_capacity(self.n);
        let max_qty = NonZeroUsize::new(k + 1).unwrap();
        let mut scratch = self.tree.create_scratch::<Minkowski<3, f64>>();
        for p in self.points.iter() {
            let neigh = self
                .tree
                .query(p)
                .nearest_n::<Minkowski<3, f64>>(max_qty)
                .with_scratch(&mut scratch)
                .execute();
            radii.push(neigh[k].distance.powf(1.0 / 3.0));
        }
        radii
    }

    /// General Minkowski p (>= 1 or +inf): distance to k-th neighbor per point
    /// (self-excluded). Common powers dispatch to specialized kiddo metrics;
    /// arbitrary finite p uses the runtime KD-tree.
    pub fn kth_neighbor_radii_minkowski(&self, p: f64, k: usize) -> Vec<f64> {
        self.kth_neighbor_radii_with_metric(MinkowskiP::new(p), k)
    }

    /// Metric-aware variant of [`Self::kth_neighbor_radii_minkowski`].
    ///
    /// The metric is revalidated/canonicalized defensively on entry.
    pub fn kth_neighbor_radii_with_metric(&self, metric: MinkowskiP, k: usize) -> Vec<f64> {
        let metric = metric.canonicalize();
        assert!(k >= 1, "k must be >= 1");
        if self.n == 0 {
            return Vec::new();
        }
        assert!(k < self.n, "k must be <= N-1 for self-queries");

        match metric.kind() {
            MinkowskiPKind::One => self.kth_neighbor_radii_manhattan(k),
            MinkowskiPKind::Two => self.kth_neighbor_radii_euclidean(k),
            MinkowskiPKind::Three => self.kth_neighbor_radii_three(k),
            MinkowskiPKind::Inf => self.kth_neighbor_radii_chebyshev(k),
            MinkowskiPKind::General(_) => {
                let tree = self.runtime_tree_for(metric);
                let mut radii = Vec::with_capacity(self.n);
                let mut scratch = RuntimeQueryScratch::with_capacity(k + 1);
                for point in &self.points {
                    // k+1 including self: the (k+1)-th nearest including the
                    // point itself is the k-th nearest other point.
                    let radius = tree
                        .kth_neighbor_radius_with_scratch(point, k + 1, &mut scratch)
                        .unwrap_or(f64::INFINITY);
                    radii.push(radius);
                }
                radii
            }
        }
    }

    /// Chebyshev metric (L-infinity): distance to k-th neighbor per point (self-excluded)
    pub fn kth_neighbor_radii_chebyshev(&self, k: usize) -> Vec<f64> {
        assert!(k >= 1);
        if self.n == 0 {
            return Vec::new();
        }
        assert!(k < self.n, "k must be <= N-1 for self-queries");

        let mut radii = Vec::with_capacity(self.n);
        let max_qty = NonZeroUsize::new(k + 1).unwrap();
        let mut scratch = self.tree.create_scratch::<Chebyshev<f64>>();
        for p in self.points.iter() {
            let neigh = self
                .tree
                .query(p)
                .nearest_n::<Chebyshev<f64>>(max_qty)
                .with_scratch(&mut scratch)
                .execute();
            radii.push(neigh[k].distance);
        }
        radii
    }

    /// Convert a 2D array to a vector of fixed-size points for batch processing.
    ///
    /// This method provides an alternative way to convert ndarray data
    /// to the point format, using row-wise iteration. It may be slower
    /// than `convert_to_points` but handles all memory layouts uniformly.
    ///
    /// # Arguments
    /// * `data` - 2D array where rows are samples and columns are dimensions
    ///
    /// # Returns
    /// Vector of [f64; K] points suitable for KD-tree construction
    pub fn points_as_vec(data: Array2<f64>) -> Vec<[f64; K]> {
        data.axis_iter(Axis(0))
            .map(|row| {
                let mut pt = [0.0; K];
                for j in 0..K {
                    pt[j] = row[j];
                }
                pt
            })
            .collect()
    }
}
