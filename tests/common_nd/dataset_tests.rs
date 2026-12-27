// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, array};
use rstest::rstest;
use std::panic;

use infomeasure::estimators::approaches::common_nd::dataset::NdDataset;
use infomeasure::estimators::approaches::expfam::utils::knn_radii;

fn brute_force_lp<const K: usize>(points: &[[f64; K]], p: f64, i: usize, j: usize) -> f64 {
    if p.is_infinite() {
        return points[i]
            .iter()
            .zip(points[j].iter())
            .map(|(pi, pj)| (pi - pj).abs())
            .fold(0.0_f64, f64::max);
    }
    let mut acc = 0.0;
    for (pi, pj) in points[i].iter().zip(points[j].iter()) {
        acc += (pi - pj).abs().powf(p);
    }
    acc.powf(1.0 / p)
}

#[test]
fn nd_dataset_from_array_construction() {
    // 2D data
    let data: Array2<f64> = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0],];
    let ds = NdDataset::<2>::from_array2(data.clone());
    assert_eq!(ds.n, 4);
    assert_eq!(ds.points.len(), 4);
    // spot-check point contents
    assert_abs_diff_eq!(ds.points[2][1], 1.0, epsilon = 1e-12);

    // 1D via Array1
    let x: Array1<f64> = Array1::from(vec![0.0, 2.0, 5.0]);
    let ds1 = NdDataset::<1>::from_array1(x.clone());
    assert_eq!(ds1.n, 3);
    assert_abs_diff_eq!(ds1.points[1][0], 2.0, epsilon = 1e-12);
}

#[rstest]
fn nd_dataset_kth_neighbor_radii_euclidean_matches_utils_knn_radii(#[values(1, 2, 3)] k: usize) {
    let data: Array2<f64> = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0],];
    let ds = NdDataset::<2>::from_array2(data.clone());
    let r_ds = ds.kth_neighbor_radii_euclidean(k);
    let r_utils = knn_radii::<2>(data.view(), k);
    assert_eq!(r_ds.len(), r_utils.len());
    for i in 0..r_ds.len() {
        assert_abs_diff_eq!(r_ds[i], r_utils[i], epsilon = 1e-12);
    }
}

#[rstest]
#[case(1, 1.0)]
#[case(3, 2.0)]
fn nd_dataset_kth_neighbor_radii_manhattan_simple_cases(#[case] k: usize, #[case] expected: f64) {
    // Points on a grid; L1 distances have easy values
    let data: Array2<f64> = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0],];
    let ds = NdDataset::<2>::from_array2(data);

    let r = ds.kth_neighbor_radii_manhattan(k);
    for &v in &r {
        assert_abs_diff_eq!(v, expected, epsilon = 1e-12);
    }
}

#[test]
fn nd_dataset_kth_neighbor_radii_minkowski_fractional_p() {
    // Small set to validate fractional p with an independent brute-force in test
    let data: Array2<f64> = array![[0.0, 0.0], [2.0, 0.0], [0.0, 3.0],];
    let ds = NdDataset::<2>::from_array2(data.clone());
    let p = 1.5f64;
    let k = 1usize;

    // Dataset method (specialized KD-tree for p = 1/2/3/inf; runtime KD-tree for arbitrary p)
    let r = ds.kth_neighbor_radii_minkowski(p, k);

    // Independent brute-force in the test for expected radii
    let points = ds.points.clone();
    let mut exp = Vec::with_capacity(points.len());
    for i in 0..points.len() {
        let mut dists: Vec<f64> = Vec::new();
        for j in 0..points.len() {
            if i != j {
                dists.push(brute_force_lp(&points, p, i, j));
            }
        }
        dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
        exp.push(dists[k - 1]);
    }

    assert_eq!(r.len(), exp.len());
    for i in 0..r.len() {
        assert_abs_diff_eq!(r[i], exp[i], epsilon = 1e-12);
    }
}

#[rstest]
#[case(1.0)]
#[case(1.5)]
#[case(2.0)]
#[case(3.0)]
#[case(f64::INFINITY)]
fn nd_dataset_kth_neighbor_radii_metric_dispatch_matches_bruteforce(#[case] p: f64) {
    let data: Array2<f64> = array![
        [0.0, 0.0],
        [2.0, 0.0],
        [0.0, 3.0],
        [1.5, 1.5],
        [-1.0, 2.0],
        [2.5, -0.5],
        [0.0, 0.0]
    ];
    let ds = NdDataset::<2>::from_array2(data);
    let k = 2usize;

    let got = ds.kth_neighbor_radii_minkowski(p, k);
    let metric = infomeasure::estimators::approaches::common_nd::MinkowskiP::new(p);
    let got_with_metric = ds.kth_neighbor_radii_with_metric(metric, k);
    assert_eq!(got, got_with_metric);

    let points = ds.points.clone();
    for (i, &radius) in got.iter().enumerate() {
        let mut dists: Vec<f64> = (0..points.len())
            .filter(|&j| j != i)
            .map(|j| brute_force_lp(&points, p, i, j))
            .collect();
        dists.sort_by(|a, b| a.total_cmp(b));
        assert_abs_diff_eq!(radius, dists[k - 1], epsilon = 1e-11);
    }

    if metric.p() == 1.0 {
        assert_eq!(got, ds.kth_neighbor_radii_manhattan(k));
    } else if metric.is_euclidean() {
        assert_eq!(got, ds.kth_neighbor_radii_euclidean(k));
    } else if metric.p() == 3.0 {
        assert_eq!(got, ds.kth_neighbor_radii_three(k));
    } else if metric.is_chebyshev() {
        assert_eq!(got, ds.kth_neighbor_radii_chebyshev(k));
    }
}

#[test]
fn nd_dataset_edge_cases_empty() {
    let empty = Array2::<f64>::zeros((0, 2));
    let ds = NdDataset::<2>::from_array2(empty);
    assert_eq!(ds.kth_neighbor_radii_euclidean(1).len(), 0);
    assert_eq!(ds.kth_neighbor_radii_manhattan(1).len(), 0);
    assert_eq!(ds.kth_neighbor_radii_minkowski(2.0, 1).len(), 0);
}

#[rstest]
#[case::euclidean("euclidean", 2, None)]
#[case::manhattan("manhattan", 2, None)]
#[case::minkowski("minkowski", 2, Some(2.0))]
#[case::minkowski_invalid_p("minkowski", 1, Some(0.0))]
#[case::minkowski_invalid_p_below_one("minkowski", 1, Some(0.5))]
#[case::minkowski_invalid_nan("minkowski", 1, Some(f64::NAN))]
#[case::minkowski_invalid_neg_inf("minkowski", 1, Some(f64::NEG_INFINITY))]
fn nd_dataset_panics(#[case] metric: &str, #[case] k: usize, #[case] p: Option<f64>) {
    let data: Array2<f64> = array![[0.0, 0.0], [1.0, 0.0]];
    let ds = NdDataset::<2>::from_array2(data);

    let result = panic::catch_unwind(move || match metric {
        "euclidean" => {
            let _ = ds.kth_neighbor_radii_euclidean(k);
        }
        "manhattan" => {
            let _ = ds.kth_neighbor_radii_manhattan(k);
        }
        "minkowski" => {
            let _ = ds.kth_neighbor_radii_minkowski(p.unwrap(), k);
        }
        _ => panic!("Unknown metric"),
    });

    assert!(result.is_err());
}
