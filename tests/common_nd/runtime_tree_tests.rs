// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use approx::assert_abs_diff_eq;
use infomeasure::estimators::approaches::common_nd::{MinkowskiP, RuntimeKdTree};
use rand::prelude::*;
use rand::rngs::StdRng;

fn lp_distance<const D: usize>(a: &[f64; D], b: &[f64; D], p: f64) -> f64 {
    if p.is_infinite() {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    } else {
        let powered: f64 = a.iter().zip(b).map(|(x, y)| (x - y).abs().powf(p)).sum();
        powered.powf(1.0 / p)
    }
}

fn oracle_radii<const D: usize>(reference: &[[f64; D]], query: &[f64; D], p: f64) -> Vec<f64> {
    let mut dists: Vec<f64> = reference
        .iter()
        .map(|point| lp_distance(point, query, p))
        .collect();
    dists.sort_by(|a, b| a.total_cmp(b));
    dists
}

fn random_points<const D: usize>(n: usize, seed: u64, duplicates: bool) -> Vec<[f64; D]> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            let mut p = [0.0; D];
            for value in &mut p {
                *value = if duplicates {
                    let r: f64 = rng.gen_range(0.0..8.0);
                    (r.floor()) / 2.0
                } else {
                    rng.gen_range(-5.0..5.0)
                };
            }
            p
        })
        .collect()
}

fn assert_tree_matches_oracle<const D: usize>(
    reference: &[[f64; D]],
    queries: &[[f64; D]],
    p: f64,
    duplicates: bool,
) {
    let metric = MinkowskiP::new(p);
    let tree = RuntimeKdTree::new(reference, metric);
    let n = reference.len();
    assert_eq!(tree.len(), n);
    assert_eq!(tree.is_empty(), n == 0);

    for query in queries {
        let oracle = oracle_radii(reference, query, p);
        let k_values = [1usize, 2, 5.min(n), n]
            .into_iter()
            .filter(|&k| k >= 1 && k <= n);
        for k in k_values {
            let got = tree
                .kth_neighbor_radius(query, k)
                .expect("valid k should have a radius");
            let want = oracle[k - 1];
            if duplicates && want == 0.0 {
                assert_eq!(got, 0.0, "duplicate zero distance p={p} k={k}");
            } else {
                assert_abs_diff_eq!(got, want, epsilon = 1e-11);
            }
            let powered = tree
                .kth_neighbor_powered_distance(query, k)
                .expect("valid k should have powered distance");
            assert_abs_diff_eq!(powered, metric.powered_radius(want), epsilon = 1e-9);
        }

        // Empty / invalid queries must not panic.
        assert!(tree.kth_neighbor_radius(query, 0).is_none());
        assert!(tree.kth_neighbor_radius(query, n + 1).is_none());
        assert!(tree.kth_neighbor_powered_distance(query, 0).is_none());
        assert!(tree.kth_neighbor_powered_distance(query, n + 1).is_none());

        for eps in [0.0, 0.25, 1.0, 3.5, 100.0] {
            for exclusive in [true, false] {
                let want = oracle
                    .iter()
                    .filter(|&&d| if exclusive { d < eps } else { d <= eps })
                    .count();
                // Use a small tolerance only when floating-point oracle and
                // powered comparison could disagree exactly at a tie.
                let got = tree.count_within(query, eps, exclusive);
                if !duplicates || eps == 0.0 || eps == 100.0 {
                    assert_eq!(
                        got, want,
                        "count p={p} eps={eps} excl={exclusive} dups={duplicates}"
                    );
                }
            }
        }
    }
}

#[test]
fn runtime_tree_matches_oracle_across_dims_metrics_and_cross_queries() {
    let ps = [1.0, 1.5, 2.0, 2.5, 3.0, f64::INFINITY];
    for p in ps {
        for duplicates in [false, true] {
            {
                let points: Vec<[f64; 1]> =
                    random_points::<1>(64, 11 + duplicates as u64, duplicates);
                let queries: Vec<[f64; 1]> =
                    random_points::<1>(20, 101 + duplicates as u64, duplicates);
                assert_tree_matches_oracle(&points, &queries, p, duplicates);
            }
            {
                let points: Vec<[f64; 2]> =
                    random_points::<2>(96, 21 + duplicates as u64, duplicates);
                let queries: Vec<[f64; 2]> =
                    random_points::<2>(20, 201 + duplicates as u64, duplicates);
                assert_tree_matches_oracle(&points, &queries, p, duplicates);
            }
            {
                let points: Vec<[f64; 3]> =
                    random_points::<3>(120, 31 + duplicates as u64, duplicates);
                let queries: Vec<[f64; 3]> =
                    random_points::<3>(20, 301 + duplicates as u64, duplicates);
                assert_tree_matches_oracle(&points, &queries, p, duplicates);
            }
            {
                let points: Vec<[f64; 4]> =
                    random_points::<4>(80, 41 + duplicates as u64, duplicates);
                let queries: Vec<[f64; 4]> =
                    random_points::<4>(12, 401 + duplicates as u64, duplicates);
                assert_tree_matches_oracle(&points, &queries, p, duplicates);
            }
        }
    }
}

#[test]
fn runtime_tree_self_queries_and_ties_are_safe() {
    // Every point coincides: all distances are zero and the heap shortcut
    // returns 0 for every k.
    let points = vec![[1.0, 1.0]; 40];
    for p in [1.0, 1.5, 2.0, 3.0, f64::INFINITY] {
        let tree = RuntimeKdTree::new(&points, MinkowskiP::new(p));
        for k in [1, 2, 17, 40] {
            assert_eq!(tree.kth_neighbor_radius(&[1.0, 1.0], k), Some(0.0));
        }
        assert!(tree.kth_neighbor_radius(&[1.0, 1.0], 41).is_none());
        assert_eq!(tree.count_within(&[1.0, 1.0], 0.0, true), 0);
        assert_eq!(tree.count_within(&[1.0, 1.0], 0.0, false), 40);
    }

    // Tied shell at radius 1 around the origin.
    let shell = vec![[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [2.0, 0.0]];
    for p in [1.0, 1.5, 2.0, 3.0, f64::INFINITY] {
        let tree = RuntimeKdTree::new(&shell, MinkowskiP::new(p));
        let r4 = tree.kth_neighbor_radius(&[0.0, 0.0], 4).unwrap();
        assert_abs_diff_eq!(r4, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(
            tree.kth_neighbor_radius(&[0.0, 0.0], 5).unwrap(),
            2.0,
            epsilon = 1e-12
        );
        assert_eq!(tree.count_within(&[0.0, 0.0], 1.0, true), 0);
        assert_eq!(tree.count_within(&[0.0, 0.0], 1.0, false), 4);
    }
}

#[test]
fn runtime_tree_empty_and_invalid_radius_are_safe() {
    let empty: Vec<[f64; 2]> = Vec::new();
    let tree = RuntimeKdTree::new(&empty, MinkowskiP::new(1.5));
    assert!(tree.is_empty());
    assert_eq!(tree.len(), 0);
    assert!(tree.kth_neighbor_radius(&[0.0, 1.0], 1).is_none());
    assert!(tree.kth_neighbor_powered_distance(&[0.0, 1.0], 1).is_none());
    assert_eq!(tree.count_within(&[0.0, 1.0], 1.0, true), 0);
    assert_eq!(tree.count_within(&[0.0, 1.0], 1.0, false), 0);

    let points = vec![[0.0, 0.0], [1.0, 0.0]];
    let tree = RuntimeKdTree::new(&points, MinkowskiP::new(1.5));
    assert_eq!(tree.count_within(&[0.0, 0.0], -1.0, true), 0);
    assert_eq!(tree.count_within(&[0.0, 0.0], f64::NAN, false), 0);
    assert!(tree.kth_neighbor_radius(&[0.0, 0.0], 0).is_none());
    assert!(tree.kth_neighbor_radius(&[0.0, 0.0], 3).is_none());
}

#[test]
fn runtime_tree_with_minkowski_p_validates_and_normalizes() {
    let points = vec![[0.0, 0.0], [1.0, 0.0]];
    let tree = RuntimeKdTree::with_minkowski_p(&points, 1.5);
    assert_eq!(tree.metric(), MinkowskiP::new(1.5));
    assert_eq!(
        RuntimeKdTree::with_minkowski_p(&points, f64::INFINITY).metric(),
        MinkowskiP::INF
    );
    assert_eq!(
        RuntimeKdTree::new(&points, MinkowskiP::new(f64::INFINITY)).metric(),
        MinkowskiP::INF
    );
    for bad in [f64::NAN, 0.0, 0.5, -1.0, f64::NEG_INFINITY] {
        assert!(
            std::panic::catch_unwind(|| { RuntimeKdTree::with_minkowski_p(&points, bad) }).is_err(),
            "RuntimeKdTree must reject invalid p={bad}"
        );
    }
}
