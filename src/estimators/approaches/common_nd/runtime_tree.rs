// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scalar runtime KD-tree for arbitrary Minkowski powers.
//!
//! The common `p = 1, 2, 3, ∞` cases use kiddo's specialized metrics, whose
//! compile-time power lets its traversal use direct arithmetic. Arbitrary finite
//! `p` (e.g. `1.5`) has no specialized kiddo metric, but an O(N²) pairwise scan
//! is too slow once estimators are used repeatedly. This tree is a compact
//! flat median-split KD-tree parameterised by a runtime [`MinkowskiP`]:
//!
//! - every node stores its bounding box, so subtrees can be pruned with the
//!   powered lower bound `Σ max(lo - q, q - hi, 0)^p` (maximum for `p = ∞`);
//! - k-th neighbour queries maintain a top-`k` max-heap in powered distance
//!   space and root the selected distance once;
//! - leaves hold contiguous ranges of the median-reordered point array and a
//!   query reuses one scratch buffer (heap + traversal stack).
//!
//! Queries handle empty trees, `k = 0`, `k > N`, duplicates and ties without
//! panicking. Results are roots of the powered k-th distance, matching the
//! convention of the specialized kiddo paths in the estimators.

use core::cmp::Ordering;
use std::collections::BinaryHeap;

use super::metric::MinkowskiP;

/// Maximum number of points stored in a leaf node.
pub(crate) const RUNTIME_LEAF_SIZE: usize = 24;

/// A distance key ordered by `f64::total_cmp` for use in the query heap.
#[derive(Debug, Clone, Copy)]
struct OrderedDist(f64);

impl PartialEq for OrderedDist {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for OrderedDist {}

impl PartialOrd for OrderedDist {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedDist {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Debug, Clone)]
enum NodeKind {
    Leaf { start: usize, end: usize },
    Split { left: usize, right: usize },
}

#[derive(Debug, Clone)]
struct Node<const K: usize> {
    lo: [f64; K],
    hi: [f64; K],
    kind: NodeKind,
}

/// Reusable per-thread query buffers for [`RuntimeKdTree`].
#[derive(Debug, Default)]
pub struct RuntimeQueryScratch {
    heap: BinaryHeap<OrderedDist>,
    stack: Vec<usize>,
}

impl RuntimeQueryScratch {
    /// Create empty scratch buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create scratch buffers pre-sized for top-`k` queries.
    pub fn with_capacity(k: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(k),
            stack: Vec::with_capacity(32),
        }
    }
}

/// Flat median-split KD-tree supporting arbitrary [`MinkowskiP`] exponents.
#[derive(Debug, Clone)]
pub struct RuntimeKdTree<const K: usize> {
    /// Points in median-reordered storage; leaves refer to contiguous ranges.
    points: Vec<[f64; K]>,
    nodes: Vec<Node<K>>,
    metric: MinkowskiP,
}

impl<const K: usize> RuntimeKdTree<K> {
    /// Build a tree over `points` using `metric`.
    ///
    /// The metric is defensively canonicalized before storage. The input slice
    /// is copied and reordered internally; the caller's slice is left untouched.
    pub fn new(points: &[[f64; K]], metric: MinkowskiP) -> Self {
        let metric = metric.canonicalize();
        let mut reordered = points.to_vec();
        let mut nodes = Vec::new();
        if !reordered.is_empty() {
            let len = reordered.len();
            build_node(&mut reordered, 0, len, &mut nodes);
        }
        Self {
            points: reordered,
            nodes,
            metric,
        }
    }

    /// Build a tree after validating `p`.
    ///
    /// # Panics
    /// Panics if `p < 1`, `NaN`, or negative infinity.
    pub fn with_minkowski_p(points: &[[f64; K]], p: f64) -> Self {
        Self::new(points, MinkowskiP::new(p))
    }

    /// Number of points in the tree.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the tree contains no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The metric used by this tree.
    pub fn metric(&self) -> MinkowskiP {
        self.metric
    }

    /// The median-reordered points backing the tree leaves.
    pub fn points(&self) -> &[[f64; K]] {
        &self.points
    }

    /// Powered distance of the `k`-th nearest neighbour (1-based, self included
    /// when the query point occurs in the tree), or `None` when `k == 0`, the
    /// tree is empty, or `k > len()`.
    pub fn kth_neighbor_powered_distance(&self, query: &[f64; K], k: usize) -> Option<f64> {
        let mut scratch = RuntimeQueryScratch::with_capacity(k.min(self.points.len()));
        self.kth_neighbor_powered_distance_with_scratch(query, k, &mut scratch)
    }

    /// Buffered variant of [`Self::kth_neighbor_powered_distance`].
    pub fn kth_neighbor_powered_distance_with_scratch(
        &self,
        query: &[f64; K],
        k: usize,
        scratch: &mut RuntimeQueryScratch,
    ) -> Option<f64> {
        if self.points.is_empty() || k == 0 || k > self.points.len() {
            return None;
        }
        let metric = self.metric;
        scratch.heap.clear();
        scratch.stack.clear();
        scratch.stack.push(0);

        while let Some(node_idx) = scratch.stack.pop() {
            let node = &self.nodes[node_idx];
            let lower = metric
                .powered_lower_bound(&node.lo, &node.hi, query)
                .next_down();
            if scratch.heap.len() == k {
                let worst = scratch.heap.peek().map_or(f64::INFINITY, |item| item.0);
                // Powered distances are non-negative; once the top-k heap is
                // full with a zero worst distance, nothing can beat it.
                if worst <= 0.0 {
                    return Some(worst);
                }
                if lower > worst {
                    continue;
                }
            }

            match node.kind {
                NodeKind::Leaf { start, end } => {
                    for point in &self.points[start..end] {
                        let distance = metric.powered_distance(point, query);
                        if scratch.heap.len() < k {
                            scratch.heap.push(OrderedDist(distance));
                        } else if let Some(mut worst) = scratch.heap.peek_mut()
                            && distance < worst.0
                        {
                            *worst = OrderedDist(distance);
                        }
                    }
                }
                NodeKind::Split { left, right } => {
                    let left_lower = metric.powered_lower_bound(
                        &self.nodes[left].lo,
                        &self.nodes[left].hi,
                        query,
                    );
                    let right_lower = metric.powered_lower_bound(
                        &self.nodes[right].lo,
                        &self.nodes[right].hi,
                        query,
                    );
                    // Visit the nearer child first: push it last (LIFO).
                    if left_lower <= right_lower {
                        scratch.stack.push(right);
                        scratch.stack.push(left);
                    } else {
                        scratch.stack.push(left);
                        scratch.stack.push(right);
                    }
                }
            }
        }

        scratch.heap.peek().map(|item| item.0)
    }

    /// Radius (rooted Lp distance) of the `k`-th nearest neighbour (1-based,
    /// self included when present), or `None` for invalid `k`/empty trees.
    pub fn kth_neighbor_radius(&self, query: &[f64; K], k: usize) -> Option<f64> {
        let mut scratch = RuntimeQueryScratch::with_capacity(k.min(self.points.len()));
        self.kth_neighbor_radius_with_scratch(query, k, &mut scratch)
    }

    /// Buffered variant of [`Self::kth_neighbor_radius`].
    pub fn kth_neighbor_radius_with_scratch(
        &self,
        query: &[f64; K],
        k: usize,
        scratch: &mut RuntimeQueryScratch,
    ) -> Option<f64> {
        let powered = self.kth_neighbor_powered_distance_with_scratch(query, k, scratch)?;
        Some(self.metric.root(powered))
    }

    /// Count tree points within radius `eps` of `query`.
    ///
    /// `exclusive = true` counts distances strictly below `eps` (`d < eps`);
    /// otherwise distances at or below `eps` are counted (`d <= eps`). Empty
    /// trees, negative radii and `NaN` radii yield zero.
    pub fn count_within(&self, query: &[f64; K], eps: f64, exclusive: bool) -> usize {
        let mut scratch = RuntimeQueryScratch::new();
        self.count_within_with_scratch(query, eps, exclusive, &mut scratch)
    }

    /// Buffered variant of [`Self::count_within`].
    pub fn count_within_with_scratch(
        &self,
        query: &[f64; K],
        eps: f64,
        exclusive: bool,
        scratch: &mut RuntimeQueryScratch,
    ) -> usize {
        if self.points.is_empty() || eps.is_nan() || eps < 0.0 {
            return 0;
        }
        let metric = self.metric;
        let powered_eps = metric.powered_radius(eps).next_up();
        let mut count = 0usize;
        scratch.stack.clear();
        scratch.stack.push(0);

        while let Some(node_idx) = scratch.stack.pop() {
            let node = &self.nodes[node_idx];
            let lower = metric
                .powered_lower_bound(&node.lo, &node.hi, query)
                .next_down();
            if exclusive {
                if lower >= powered_eps {
                    continue;
                }
            } else if lower > powered_eps {
                continue;
            }

            match node.kind {
                NodeKind::Leaf { start, end } => {
                    for point in &self.points[start..end] {
                        let distance = metric.powered_distance(point, query);
                        let rooted = metric.root(distance);
                        if if exclusive {
                            rooted < eps
                        } else {
                            rooted <= eps
                        } {
                            count += 1;
                        }
                    }
                }
                NodeKind::Split { left, right } => {
                    scratch.stack.push(right);
                    scratch.stack.push(left);
                }
            }
        }
        count
    }
}

fn bbox<const K: usize>(points: &[[f64; K]]) -> ([f64; K], [f64; K]) {
    let first = points[0];
    let mut lo = first;
    let mut hi = first;
    for point in &points[1..] {
        for axis in 0..K {
            let v = point[axis];
            if v < lo[axis] {
                lo[axis] = v;
            }
            if v > hi[axis] {
                hi[axis] = v;
            }
        }
    }
    (lo, hi)
}

fn build_node<const K: usize>(
    points: &mut [[f64; K]],
    start: usize,
    end: usize,
    nodes: &mut Vec<Node<K>>,
) -> usize {
    let (lo, hi) = bbox(&points[start..end]);
    let node_idx = nodes.len();
    nodes.push(Node {
        lo,
        hi,
        kind: NodeKind::Leaf { start, end },
    });

    let len = end - start;
    if K == 0 || len <= RUNTIME_LEAF_SIZE {
        return node_idx;
    }

    let mut axis = 0usize;
    let mut widest = hi[0] - lo[0];
    for d in 1..K {
        let span = hi[d] - lo[d];
        if span > widest {
            widest = span;
            axis = d;
        }
    }

    let mid = start + len / 2;
    points[start..end].select_nth_unstable_by(mid - start, |a, b| a[axis].total_cmp(&b[axis]));

    let left = build_node(points, start, mid, nodes);
    let right = build_node(points, mid, end, nodes);
    nodes[node_idx].kind = NodeKind::Split { left, right };
    node_idx
}
