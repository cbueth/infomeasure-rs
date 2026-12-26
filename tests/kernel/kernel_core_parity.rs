// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Core regression tests for kernel box-boundary, Gaussian rank/truncation,
//! query-only cross-entropy and validation behavior.

use approx::assert_relative_eq;
use infomeasure::estimators::approaches::kernel::{KernelEntropy, KernelError};
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::{CrossEntropy, GlobalValue, JointEntropy, LocalValues};
use infomeasure::{new_kernel_cmi, new_kernel_cte, new_kernel_mi, new_kernel_te};
use ndarray::{Array1, Array2, array};

fn assert_array_close(got: &[f64], want: &[f64], max_relative: f64, epsilon: f64) {
    assert_eq!(got.len(), want.len(), "array length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() <= epsilon + max_relative * w.abs(),
            "array mismatch at index {i}: got {g}, want {w}"
        );
    }
}

fn det_data(n: usize, k: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, k), |(i, j)| {
        (((i * 37 + j * 101) % 1000) as f64) / 100.0
    })
}

// ---------------------------------------------------------------------------
// Box boundary parity
// ---------------------------------------------------------------------------

#[test]
fn box_decimal_boundary_matches_python() {
    // [0.1, 0.4] has difference 0.4 - 0.1 == 0.30000000000000004 > 0.3,
    // so with bandwidth 0.6 neither point sees the other. Python entropy is
    // -ln(1 / (2 * 0.6)) = 0.1823215567939546. An epsilon radius wrongly
    // included the neighbor and produced -0.5108256.
    let data = Array1::from(vec![0.1, 0.4]);
    let est = KernelEntropy::<1>::try_new(data, 0.6).expect("valid box estimator");
    let local = est.local_values();
    assert_array_close(
        local.as_slice().unwrap(),
        &[0.1823215567939546, 0.1823215567939546],
        1e-12,
        1e-12,
    );
    assert_relative_eq!(
        est.global_value(),
        0.1823215567939546,
        epsilon = 1e-12,
        max_relative = 1e-12
    );
    let legacy = est.box_kernel_local_values_legacy();
    assert_relative_eq!(legacy[0], local[0], epsilon = 1e-12);
    assert_relative_eq!(legacy[1], local[1], epsilon = 1e-12);
}

#[test]
fn box_exact_binary_boundary_retained() {
    // With bandwidth 2 -> radius 1, the integer boundary neighbors are
    // exactly at distance 1 and must be included.
    let data = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let est = KernelEntropy::<1>::try_new(data, 2.0).expect("valid box estimator");
    let local = est.local_values();
    let expected = [
        -(0.2_f64).ln(),
        -(0.3_f64).ln(),
        -(0.3_f64).ln(),
        -(0.3_f64).ln(),
        -(0.2_f64).ln(),
    ];
    assert_array_close(local.as_slice().unwrap(), &expected, 1e-12, 1e-12);
    assert_relative_eq!(
        est.global_value(),
        1.3661588475692017,
        epsilon = 1e-12,
        max_relative = 1e-12
    );
}

#[test]
fn box_nextafter_boundary_inclusive() {
    let query = array![[0.0_f64]];
    let exact =
        KernelEntropy::<1>::try_new(Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap(), 2.0)
            .unwrap();
    let inside = KernelEntropy::<1>::try_new(
        Array2::from_shape_vec((2, 1), vec![0.0, 1.0_f64.next_down()]).unwrap(),
        2.0,
    )
    .unwrap();
    let outside = KernelEntropy::<1>::try_new(
        Array2::from_shape_vec((2, 1), vec![0.0, 1.0_f64.next_up()]).unwrap(),
        2.0,
    )
    .unwrap();

    let d_exact = exact.try_evaluate_density_at_points(&query).unwrap()[0];
    let d_inside = inside.try_evaluate_density_at_points(&query).unwrap()[0];
    let d_outside = outside.try_evaluate_density_at_points(&query).unwrap()[0];
    // Volume = bandwidth = 2 for K=1, N=2: count=2 -> 2 / (2*2) = 0.5;
    // count=1 -> 0.25.
    assert_relative_eq!(d_exact, 0.5, epsilon = 1e-15);
    assert_relative_eq!(d_inside, 0.5, epsilon = 1e-15);
    assert_relative_eq!(d_outside, 0.25, epsilon = 1e-15);
}

#[test]
fn box_duplicates_grid_and_zero_density_cross() {
    // Duplicates all remain inside each other's exact box.
    let dup = KernelEntropy::<1>::try_new(Array1::from(vec![0.0; 3]), 0.5).unwrap();
    assert_array_close(
        dup.kde_probability_density().as_slice().unwrap(),
        &[2.0, 2.0, 2.0],
        1e-15,
        1e-15,
    );
    assert_relative_eq!(
        dup.global_value(),
        -std::f64::consts::LN_2,
        epsilon = 1e-12,
        max_relative = 1e-12
    );

    // Decimal grid parity against explicit inclusive Chebyshev counting.
    let grid: Vec<[f64; 2]> = (0..3)
        .flat_map(|i| (0..3).map(move |j| [i as f64 * 0.1, j as f64 * 0.1]))
        .collect();
    let data =
        Array2::from_shape_vec((grid.len(), 2), grid.iter().flatten().copied().collect()).unwrap();
    let queries =
        Array2::from_shape_vec((4, 2), vec![-0.1, 0.0, 0.0, 0.0, 0.1, 0.1, 0.5, 0.5]).unwrap();
    let est = KernelEntropy::<2>::try_new(data, 0.2).unwrap();
    let got = est.try_evaluate_density_at_points(&queries).unwrap();
    let r = 0.1;
    let n_volume = grid.len() as f64 * 0.2_f64.powi(2);
    let want: Vec<f64> = queries
        .rows()
        .into_iter()
        .map(|q| {
            let count = grid
                .iter()
                .filter(|p| (q[0] - p[0]).abs().max((q[1] - p[1]).abs()) <= r)
                .count();
            count as f64 / n_volume
        })
        .collect();
    assert_array_close(got.as_slice().unwrap(), &want, 1e-14, 1e-14);

    // Box cross-entropy: zero-density P points contribute 0 to the log sum
    // but stay in the 1/N_P denominator, matching Python.
    let q =
        KernelEntropy::<1>::try_new(Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap(), 1.0)
            .unwrap();
    let p = array![[0.0_f64], [2.0], [0.25]];
    let densities = q.try_evaluate_density_at_points(&p).unwrap();
    assert_array_close(
        densities.as_slice().unwrap(),
        &[0.5, 0.0, 0.5],
        1e-15,
        1e-15,
    );
    assert_relative_eq!(
        q.try_cross_entropy_at_points(&p).unwrap(),
        0.46209812037329684,
        epsilon = 1e-12,
        max_relative = 1e-12
    );
}

// ---------------------------------------------------------------------------
// Gaussian rank / PCA parity
// ---------------------------------------------------------------------------

#[test]
fn gaussian_constant_column_and_rank_reduction_matches_python() {
    let const_col = array![[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0], [0.0, 5.0]];
    let est = KernelEntropy::<2>::try_new_with_kernel_type(const_col, "gaussian".to_string(), 1.0)
        .expect("rank-1 gaussian is valid");
    assert_eq!(est.gaussian_effective_rank(), 1);
    assert_array_close(
        est.kde_probability_density().as_slice().unwrap(),
        &[
            0.12485069355183522,
            0.16410904849867677,
            0.1784419589331594,
            0.16410904849867675,
            0.1248506935518352,
        ],
        1e-11,
        1e-12,
    );

    let three_dim = array![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 2.0],
        [0.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
        [2.0, 0.0, 4.0]
    ];
    let est3 = KernelEntropy::<3>::try_new_with_kernel_type(three_dim, "gaussian".to_string(), 1.0)
        .expect("rank-2 gaussian is valid");
    assert_eq!(est3.gaussian_effective_rank(), 2);
    assert_array_close(
        est3.kde_probability_density().as_slice().unwrap(),
        &[
            0.05029618180009272,
            0.06626131389807814,
            0.053713664311814915,
            0.053713664311814915,
            0.050296181800092724,
        ],
        1e-11,
        1e-12,
    );
    assert_relative_eq!(
        est3.global_value(),
        2.908395397248058,
        epsilon = 1e-11,
        max_relative = 1e-11
    );
}

#[test]
fn gaussian_eigenvalue_threshold_unscaled() {
    // Second covariance eigenvalue is ~3.33e-11 (< 1e-10): dropped -> rank 1.
    let below = array![
        [1.0, 5.0e-6],
        [1.0, -5.0e-6],
        [-1.0, 5.0e-6],
        [-1.0, -5.0e-6]
    ];
    // Second covariance eigenvalue is ~1.33e-10 (> 1e-10): retained -> rank 2.
    let above = array![
        [1.0, 1.0e-5],
        [1.0, -1.0e-5],
        [-1.0, 1.0e-5],
        [-1.0, -1.0e-5]
    ];

    for bw in [1.0, 2.0] {
        let below_est =
            KernelEntropy::<2>::try_new_with_kernel_type(below.clone(), "gaussian".to_string(), bw)
                .unwrap();
        assert_eq!(below_est.gaussian_effective_rank(), 1);
        let expected_below = if bw == 1.0 {
            vec![0.21129215718661004; 4]
        } else {
            vec![0.1457371435719975; 4]
        };
        assert_array_close(
            below_est.kde_probability_density().as_slice().unwrap(),
            &expected_below,
            1e-10,
            1e-12,
        );

        let above_est =
            KernelEntropy::<2>::try_new_with_kernel_type(above.clone(), "gaussian".to_string(), bw)
                .unwrap();
        assert_eq!(above_est.gaussian_effective_rank(), 2);
        let expected_above = if bw == 1.0 {
            4464.437568857113
        } else {
            2123.931501652501
        };
        assert_array_close(
            above_est.kde_probability_density().as_slice().unwrap(),
            &[expected_above; 4],
            1e-9,
            1e-9,
        );
    }
}

#[test]
fn gaussian_rank2_high_dim_and_large_n_parity() {
    // 4-D data lying in a 2-D subspace: Python reference global entropy and
    // first self-density.
    let base = det_data(180, 2);
    let n = base.nrows();
    let rank2 = Array2::from_shape_fn((n, 4), |(i, j)| match j {
        0 => base[[i, 0]],
        1 => base[[i, 1]],
        2 => 2.0 * base[[i, 0]] - base[[i, 1]],
        _ => 0.5 * base[[i, 1]] + 0.25 * base[[i, 0]],
    });
    let est = KernelEntropy::<4>::try_new_with_kernel_type(rank2, "gaussian".to_string(), 0.7)
        .expect("rank-2 4-D gaussian");
    assert_eq!(est.gaussian_effective_rank(), 2);
    assert_relative_eq!(
        est.global_value(),
        5.294420617831215,
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    let densities = est
        .try_evaluate_density_at_points(&array![[
            base[[0, 0]],
            base[[0, 1]],
            2.0 * base[[0, 0]] - base[[0, 1]],
            0.5 * base[[0, 1]] + 0.25 * base[[0, 0]]
        ]])
        .unwrap();
    assert_relative_eq!(
        densities[0],
        0.0033768730896879813,
        epsilon = 1e-12,
        max_relative = 1e-10
    );

    // Full-rank higher-dimensional/large-N parity.
    let est4_a =
        KernelEntropy::<4>::try_new_with_kernel_type(det_data(300, 4), "gaussian".to_string(), 0.5)
            .unwrap();
    assert_relative_eq!(
        est4_a.global_value(),
        6.659822872955226,
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    assert_relative_eq!(
        est4_a.kde_probability_density()[0],
        0.0008476348829347544,
        epsilon = 1e-14,
        max_relative = 1e-10
    );

    let est4_b =
        KernelEntropy::<4>::try_new_with_kernel_type(det_data(300, 4), "gaussian".to_string(), 1.0)
            .unwrap();
    assert_relative_eq!(
        est4_b.global_value(),
        9.003152865930513,
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    assert_relative_eq!(
        est4_b.kde_probability_density()[0],
        0.00010883329911897012,
        epsilon = 1e-14,
        max_relative = 1e-10
    );

    let est3 =
        KernelEntropy::<3>::try_new_with_kernel_type(det_data(500, 3), "gaussian".to_string(), 0.8)
            .unwrap();
    assert_relative_eq!(
        est3.global_value(),
        6.383508620749477,
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    assert_relative_eq!(
        est3.kde_probability_density()[0],
        0.0012926980676345604,
        epsilon = 1e-14,
        max_relative = 1e-10
    );
}

// ---------------------------------------------------------------------------
// Gaussian truncation / far-tail parity
// ---------------------------------------------------------------------------

#[test]
fn gaussian_far_tail_cross_entropy_full_sum() {
    let p = array![[0.0_f64], [6.0]];
    let q = array![[0.0_f64], [1.0]];
    let q_est =
        KernelEntropy::<1>::try_new_with_kernel_type(q.clone(), "gaussian".to_string(), 0.5)
            .expect("Q gaussian");
    let densities = q_est.try_evaluate_density_at_points(&p).unwrap();
    assert_relative_eq!(
        densities[1],
        2.0988281156772383e-44,
        epsilon = 0.0,
        max_relative = 1e-9
    );
    assert_relative_eq!(
        q_est.try_cross_entropy_at_points(&p).unwrap(),
        50.563289978965784,
        epsilon = 1e-10,
        max_relative = 1e-12
    );
    // Legacy trait path must use the same full sum.
    let p_est = KernelEntropy::<1>::new_with_kernel_type(p, "gaussian".to_string(), 0.5);
    assert_relative_eq!(
        p_est.cross_entropy(&q_est),
        50.563289978965784,
        epsilon = 1e-10,
        max_relative = 1e-12
    );

    let p2 = array![[0.0_f64, 0.0], [6.0, 0.0]];
    let q2 = array![[0.0_f64, 0.0], [1.0, 0.0]];
    let q2_est = KernelEntropy::<2>::try_new_with_kernel_type(q2, "gaussian".to_string(), 0.5)
        .expect("rank-reduced Q");
    assert_eq!(q2_est.gaussian_effective_rank(), 1);
    assert_relative_eq!(
        q2_est.try_cross_entropy_at_points(&p2).unwrap(),
        50.563289978965784,
        epsilon = 1e-10,
        max_relative = 1e-12
    );
}

#[test]
fn gaussian_n_5000_5001_and_high_dim_large_n_query_parity() {
    let queries = array![[3.0_f64], [3.5], [4.0]];
    for (n, expected) in [
        (
            5000usize,
            [
                0.00013403112040243445,
                1.4902919118454394e-06,
                6.097185637055579e-09,
            ],
        ),
        (
            5001,
            [
                0.00013405784086485185,
                1.4905884802465045e-06,
                6.09839629604585e-09,
            ],
        ),
    ] {
        let data = Array2::from_shape_fn((n, 1), |(i, _)| if i % 2 == 0 { 1.0 } else { -1.0 });
        let est = KernelEntropy::<1>::try_new_with_kernel_type(data, "gaussian".to_string(), 0.5)
            .expect("large gaussian");
        let got = est.try_evaluate_density_at_points(&queries).unwrap();
        assert_array_close(got.as_slice().unwrap(), &expected, 1e-9, 0.0);
    }

    // High-dimensional large-N query-only cross-entropy parity.
    let data = det_data(2000, 6);
    let est = KernelEntropy::<6>::try_new_with_kernel_type(data, "gaussian".to_string(), 0.5)
        .expect("high-d gaussian");
    assert_eq!(est.gaussian_effective_rank(), 6);
    let p = array![
        [5.0_f64, 5.0, 5.0, 5.0, 5.0, 5.0],
        [10.0, 0.0, 10.0, 0.0, 10.0, 0.0]
    ];
    let densities = est.try_evaluate_density_at_points(&p).unwrap();
    assert_array_close(
        densities.as_slice().unwrap(),
        &[1.8422888033327013e-05, 1.5461171948144155e-39],
        1e-8,
        0.0,
    );
    assert_relative_eq!(
        est.try_cross_entropy_at_points(&p).unwrap(),
        50.13349431290368,
        epsilon = 1e-9,
        max_relative = 1e-9
    );
}

// ---------------------------------------------------------------------------
// Query-only cross-entropy and row/column/non-finite checks
// ---------------------------------------------------------------------------

#[test]
fn query_only_cross_entropy_rank_cases() {
    // P rank-deficient (constant) while Q is full rank: P's covariance/model
    // must not affect Q evaluation.
    let p_const = array![[0.0_f64, 0.0], [0.0, 0.0], [0.0, 0.0]];
    let q_full = array![[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let q_full_est =
        KernelEntropy::<2>::try_new_with_kernel_type(q_full, "gaussian".to_string(), 0.5).unwrap();
    assert_eq!(q_full_est.gaussian_effective_rank(), 2);
    assert_relative_eq!(
        q_full_est.try_cross_entropy_at_points(&p_const).unwrap(),
        0.7343134074657748,
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    assert_array_close(
        q_full_est
            .try_evaluate_density_at_points(&p_const)
            .unwrap()
            .as_slice()
            .unwrap(),
        &[0.47983479689068587; 3],
        1e-10,
        1e-12,
    );
    // Compatibility-constructed P with a deferred rank-zero error still works
    // as the query side of the trait because only its raw points are needed.
    let p_compat = KernelEntropy::<2>::new_2d(p_const.clone(), "gaussian".to_string(), 0.5);
    assert!(matches!(
        p_compat.validation_error,
        Some(KernelError::EffectiveRankZero)
    ));
    assert_relative_eq!(
        p_compat.cross_entropy(&q_full_est),
        0.7343134074657748,
        epsilon = 1e-10,
        max_relative = 1e-10
    );

    // Q rank-deficient (constant column, rank 1), P full rank.
    let p_full = array![
        [0.0_f64, 0.0],
        [1.0, 1.0],
        [2.0, 0.0],
        [3.0, 2.0],
        [4.0, 1.0]
    ];
    let q_rank1 = array![[0.0_f64, 1.0], [0.0, 2.0], [0.0, 4.0], [0.0, 5.0]];
    let q_rank1_est =
        KernelEntropy::<2>::try_new_with_kernel_type(q_rank1, "gaussian".to_string(), 0.5).unwrap();
    assert_eq!(q_rank1_est.gaussian_effective_rank(), 1);
    assert_relative_eq!(
        q_rank1_est.try_cross_entropy_at_points(&p_full).unwrap(),
        2.1172290581402704,
        epsilon = 1e-10,
        max_relative = 1e-10
    );
    assert_array_close(
        q_rank1_est
            .try_evaluate_density_at_points(&p_full)
            .unwrap()
            .as_slice()
            .unwrap(),
        &[
            0.06987913803359319,
            0.16971603026425316,
            0.06987913803359319,
            0.17962000632106456,
            0.16971603026425316,
        ],
        1e-10,
        1e-12,
    );
}

#[test]
fn cross_entropy_row_counts_and_input_validation() {
    let q = KernelEntropy::<1>::try_new_with_kernel_type(
        Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap(),
        "gaussian".to_string(),
        0.5,
    )
    .unwrap();
    let p = array![[0.0_f64], [0.5], [2.0]];
    assert_array_close(
        q.try_evaluate_density_at_points(&p)
            .unwrap()
            .as_slice()
            .unwrap(),
        &[0.5745230762248024, 0.4151074974205948, 0.01033355616821939],
        1e-10,
        1e-12,
    );
    assert_relative_eq!(
        q.try_cross_entropy_at_points(&p).unwrap(),
        2.0019305253676225,
        epsilon = 1e-10,
        max_relative = 1e-10
    );

    // Single-row P is supported even though Python's squeeze path is quirky.
    let p_single = array![[0.0_f64]];
    let single_density = q.try_evaluate_density_at_points(&p_single).unwrap()[0];
    assert_relative_eq!(
        single_density,
        0.5745230762248024,
        epsilon = 1e-12,
        max_relative = 1e-12
    );
    assert_relative_eq!(
        q.try_cross_entropy_at_points(&p_single).unwrap(),
        -single_density.ln(),
        epsilon = 1e-12,
        max_relative = 1e-12
    );

    // Column mismatch, empty query, non-finite query.
    let bad_cols = array![[0.0_f64, 1.0]];
    assert!(matches!(
        q.try_evaluate_density_at_points(&bad_cols),
        Err(KernelError::DimensionMismatch {
            expected: 1,
            actual: 2
        })
    ));
    let empty = Array2::<f64>::zeros((0, 1));
    assert!(matches!(
        q.try_evaluate_density_at_points(&empty),
        Err(KernelError::EmptyQueryPoints)
    ));
    assert!(matches!(
        q.try_cross_entropy_at_points(&empty),
        Err(KernelError::EmptyQueryPoints)
    ));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let points = array![[bad]];
        assert!(matches!(
            q.try_evaluate_density_at_points(&points),
            Err(KernelError::NonFiniteInput { row: 0, column: 0 })
        ));
    }
}

// ---------------------------------------------------------------------------
// Construction / validation errors and no-panic compatibility paths
// ---------------------------------------------------------------------------

#[test]
fn kernel_validation_errors_are_structured() {
    let good = Array1::from(vec![0.0, 1.0, 2.0]);

    for bandwidth in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            matches!(
                KernelEntropy::<1>::try_new(good.clone(), bandwidth),
                Err(KernelError::InvalidBandwidth { .. })
            ),
            "bandwidth {bandwidth} should be rejected"
        );
    }
    for kernel in ["invalid", "", "epanechnikov"] {
        assert!(matches!(
            KernelEntropy::<1>::try_new_with_kernel_type(good.clone(), kernel.to_string(), 1.0),
            Err(KernelError::UnsupportedKernel { .. })
        ));
    }
    // Kernel names are case-insensitive for existing compatibility.
    assert!(
        KernelEntropy::<1>::try_new_with_kernel_type(good.clone(), "Gaussian".to_string(), 1.0)
            .is_ok()
    );

    assert!(matches!(
        KernelEntropy::<1>::try_new(Array1::<f64>::from(vec![]), 1.0),
        Err(KernelError::EmptyData)
    ));
    assert!(matches!(
        KernelEntropy::<1>::try_new(Array2::<f64>::zeros((0, 1)), 1.0),
        Err(KernelError::EmptyData)
    ));
    assert!(matches!(
        KernelEntropy::<2>::try_new(good.clone(), 1.0),
        Err(KernelError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));
    let three_cols = Array2::<f64>::zeros((3, 3));
    assert!(matches!(
        KernelEntropy::<2>::try_new(three_cols, 1.0),
        Err(KernelError::DimensionMismatch {
            expected: 2,
            actual: 3
        })
    ));

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            KernelEntropy::<1>::try_new(Array1::from(vec![0.0, bad]), 1.0),
            Err(KernelError::NonFiniteInput { row: 1, column: 0 })
        ));
        let two_d = array![[0.0_f64, 1.0], [bad, 2.0]];
        assert!(matches!(
            KernelEntropy::<2>::try_new(two_d, 1.0),
            Err(KernelError::NonFiniteInput { row: 1, column: 0 })
        ));
    }

    // Gaussian edge cases: N=1 and all-constant data are structured errors.
    assert!(matches!(
        KernelEntropy::<1>::try_new_with_kernel_type(
            Array1::from(vec![1.0]),
            "gaussian".to_string(),
            1.0
        ),
        Err(KernelError::TooFewSamples {
            n_samples: 1,
            minimum: 2
        })
    ));
    assert!(matches!(
        KernelEntropy::<1>::try_new_with_kernel_type(
            Array1::from(vec![2.0; 5]),
            "gaussian".to_string(),
            1.0
        ),
        Err(KernelError::EffectiveRankZero)
    ));
    let all_constant = Array2::from_shape_vec((5, 2), [2.0, 3.0].repeat(5)).unwrap();
    assert!(matches!(
        KernelEntropy::<2>::try_new_with_kernel_type(all_constant, "gaussian".to_string(), 1.0),
        Err(KernelError::EffectiveRankZero)
    ));

    // Box with one sample is valid in Python and remains valid.
    let box_single = KernelEntropy::<1>::try_new(Array1::from(vec![1.0]), 1.0).unwrap();
    assert_relative_eq!(
        box_single.global_value(),
        0.0,
        epsilon = 1e-15,
        max_relative = 1e-15
    );

    // Compatibility constructors never panic: invalid state is deferred and
    // density evaluation yields NaN instead of panicking.
    let invalid_box = KernelEntropy::<1>::new_with_kernel_type(
        Array1::from(vec![0.0, 1.0]),
        "invalid".to_string(),
        1.0,
    );
    assert!(matches!(
        invalid_box.validation_error,
        Some(KernelError::UnsupportedKernel { .. })
    ));
    assert!(
        invalid_box
            .kde_probability_density()
            .iter()
            .all(|v| v.is_nan())
    );
    assert!(invalid_box.global_value().is_nan());

    let invalid_gauss = KernelEntropy::<1>::new_with_kernel_type(
        Array1::from(vec![0.0, 1.0]),
        "gaussian".to_string(),
        0.0,
    );
    assert!(
        invalid_gauss
            .kde_probability_density()
            .iter()
            .all(|v| v.is_nan())
    );
    assert!(invalid_gauss.global_value().is_nan());

    // Joint entropy reports mismatched input counts/lengths as NaN instead of panicking.
    let one_series = [Array1::from(vec![1.0, 2.0])];
    assert!(KernelEntropy::<2>::joint_entropy(&one_series, ("box".to_string(), 1.0)).is_nan());
    let unequal_lengths = [Array1::from(vec![1.0, 2.0]), Array1::from(vec![1.0])];
    assert!(KernelEntropy::<2>::joint_entropy(&unequal_lengths, ("box".to_string(), 1.0)).is_nan());
}

// ---------------------------------------------------------------------------
// Review follow-ups: empty/deferred safety, normalization factor, wrapper
// validation, force_cpu propagation, GPU batching guards
// ---------------------------------------------------------------------------

#[test]
fn empty_compatibility_and_facade_global_values_are_nan() {
    let empty_1d = Array1::<f64>::from(vec![]);
    let empty_2d = Array2::<f64>::zeros((0, 2));
    for kernel in ["box", "gaussian"] {
        let est =
            KernelEntropy::<1>::new_with_kernel_type(empty_1d.clone(), kernel.to_string(), 1.0);
        assert_eq!(est.n_samples, 0);
        assert!(matches!(est.validation_error, Some(KernelError::EmptyData)));
        assert!(est.local_values().is_empty());
        assert!(est.global_value().is_nan());
        assert!(est.kde_probability_density().is_empty());
        assert!(matches!(
            KernelEntropy::<1>::try_new_with_kernel_type(empty_1d.clone(), kernel.to_string(), 1.0),
            Err(KernelError::EmptyData)
        ));

        let est_2d =
            KernelEntropy::<2>::new_with_kernel_type(empty_2d.clone(), kernel.to_string(), 1.0);
        assert!(matches!(
            est_2d.validation_error,
            Some(KernelError::EmptyData)
        ));
        assert!(est_2d.local_values().is_empty());
        assert!(est_2d.global_value().is_nan());
    }

    // Facade compatibility constructors must also return NaN, not panic.
    assert!(
        Entropy::new_kernel(empty_1d.clone(), 1.0)
            .global_value()
            .is_nan()
    );
    assert!(
        Entropy::new_kernel_with_type(empty_1d.clone(), "gaussian".to_string(), 1.0)
            .global_value()
            .is_nan()
    );
    assert!(
        Entropy::nd_kernel::<2>(empty_2d.clone(), 1.0)
            .global_value()
            .is_nan()
    );
    assert!(
        Entropy::nd_kernel_with_type::<2>(empty_2d.clone(), "box".to_string(), 1.0)
            .global_value()
            .is_nan()
    );
    assert!(matches!(
        Entropy::try_new_kernel(empty_1d.clone(), 1.0),
        Err(KernelError::EmptyData)
    ));
    assert!(matches!(
        Entropy::try_new_kernel_with_type(empty_1d.clone(), "gaussian".to_string(), 1.0),
        Err(KernelError::EmptyData)
    ));
    assert!(matches!(
        Entropy::try_nd_kernel::<2>(empty_2d.clone(), 1.0),
        Err(KernelError::EmptyData)
    ));
    assert!(matches!(
        Entropy::try_nd_kernel_with_type::<2>(empty_2d.clone(), "gaussian".to_string(), 1.0),
        Err(KernelError::EmptyData)
    ));

    // Facade fallible constructors for valid data remain usable.
    let data = array![[0.0_f64], [1.0], [2.0], [3.0]];
    let est = Entropy::try_new_kernel(data.clone(), 1.0).unwrap();
    assert!(est.global_value().is_finite());
    let est = Entropy::try_new_kernel_with_type(data.clone(), "gaussian".to_string(), 1.0).unwrap();
    assert!(est.global_value().is_finite());
    let data2 = array![[0.0_f64, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]];
    let est = Entropy::try_nd_kernel::<2>(data2.clone(), 1.0).unwrap();
    assert!(est.global_value().is_finite());
    let est = Entropy::try_nd_kernel_with_type::<2>(data2, "gaussian".to_string(), 1.0).unwrap();
    assert!(est.global_value().is_finite());
}

#[test]
fn gaussian_normalization_factor_gated_by_kernel_and_validation() {
    let box_est = KernelEntropy::<1>::try_new(Array1::from(vec![1.0, 2.0, 3.0]), 1.0).unwrap();
    assert_eq!(box_est.gaussian_effective_rank(), 0);
    assert_eq!(box_est.gaussian_normalization_factor(), None);

    let gauss = KernelEntropy::<1>::try_new_with_kernel_type(
        Array1::from(vec![1.0, 2.0, 3.0]),
        "gaussian".to_string(),
        1.0,
    )
    .unwrap();
    assert!(gauss.gaussian_normalization_factor().unwrap() > 0.0);
    assert_eq!(gauss.gaussian_effective_rank(), 1);

    for invalid in [
        KernelEntropy::<1>::new_with_kernel_type(
            Array1::from(vec![1.0, 2.0]),
            "gaussian".to_string(),
            0.0,
        ),
        KernelEntropy::<1>::new_with_kernel_type(
            Array1::from(vec![1.0, 2.0]),
            "invalid".to_string(),
            1.0,
        ),
        KernelEntropy::<1>::new_with_kernel_type(
            Array1::from(vec![2.0, 2.0]),
            "gaussian".to_string(),
            1.0,
        ),
        KernelEntropy::<1>::new(Array1::<f64>::from(vec![]), 1.0),
    ] {
        assert!(invalid.validation_error.is_some());
        assert_eq!(invalid.gaussian_normalization_factor(), None);
    }
}

#[test]
fn kernel_wrapper_invalid_inputs_return_nan_without_panicking() {
    let empty = Array2::<f64>::zeros((0, 1));
    let empty_series: Vec<Array2<f64>> = vec![];
    let missing_series = vec![Array2::<f64>::zeros((3, 1))];
    let mismatched_series = vec![
        Array2::<f64>::from_shape_vec((3, 1), vec![0.0, 1.0, 2.0]).unwrap(),
        Array2::<f64>::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap(),
    ];
    let zero_cols_series = vec![Array2::<f64>::zeros((3, 1)), Array2::<f64>::zeros((3, 0))];
    let wrong_cols_series = vec![
        Array2::<f64>::from_shape_vec((3, 2), vec![0.0; 6]).unwrap(),
        Array2::<f64>::from_shape_vec((3, 2), vec![1.0; 6]).unwrap(),
    ];
    let valid_a = Array2::<f64>::from_shape_vec((4, 1), vec![0.0, 1.0, 0.0, 1.0]).unwrap();
    let valid_b = Array2::<f64>::from_shape_vec((4, 1), vec![1.0, 0.0, 1.0, 0.0]).unwrap();

    for series in [
        &empty_series,
        &missing_series,
        &mismatched_series,
        &zero_cols_series,
        &wrong_cols_series,
    ] {
        let mi = new_kernel_mi!(series.as_slice(), "box".to_string(), 1.0, 1, 1);
        assert!(mi.global_value().is_nan());
        assert!(mi.local_values().iter().all(|v| v.is_nan()) || mi.local_values().is_empty());
    }

    // Invalid kernel/bandwidth propagates through wrappers as NaN, not 0/panic.
    let valid_series = [valid_a.clone(), valid_b.clone()];
    let bad_bw_mi = new_kernel_mi!(valid_series.as_slice(), "box".to_string(), 0.0, 1, 1);
    assert!(bad_bw_mi.global_value().is_nan());
    let bad_kernel_mi = new_kernel_mi!(valid_series.as_slice(), "invalid".to_string(), 1.0, 1, 1);
    assert!(bad_kernel_mi.global_value().is_nan());

    // CMI empty/short/mismatched conditioning.
    let bad_cmi_cases = [
        (vec![], Array2::<f64>::zeros((3, 1))),
        (missing_series.clone(), Array2::<f64>::zeros((3, 1))),
        (
            vec![valid_a.clone(), valid_b.clone()],
            Array2::<f64>::zeros((2, 1)),
        ),
        (
            vec![valid_a.clone(), valid_b.clone()],
            Array2::<f64>::zeros((4, 0)),
        ),
        (
            vec![valid_a.clone(), valid_b.clone()],
            Array2::<f64>::zeros((4, 2)),
        ),
    ];
    for (series, cond) in &bad_cmi_cases {
        let cmi = new_kernel_cmi!(series.as_slice(), cond, "box".to_string(), 1.0, 1, 1, 1);
        assert!(cmi.global_value().is_nan());
        let _ = cmi.local_values();
    }

    // TE empty/short/mismatched/column-mismatched inputs.
    let te_cases = [
        (Array2::<f64>::zeros((0, 1)), Array2::<f64>::zeros((0, 1))),
        (Array2::<f64>::zeros((1, 1)), Array2::<f64>::zeros((1, 1))),
        (Array2::<f64>::zeros((3, 1)), Array2::<f64>::zeros((2, 1))),
        (Array2::<f64>::zeros((4, 2)), Array2::<f64>::zeros((4, 1))),
    ];
    for (source, dest) in &te_cases {
        let te = new_kernel_te!(source, dest, 1, 1, 1, 1, 1, "box".to_string(), 1.0);
        assert!(te.global_value().is_nan());
        let _ = te.local_values();
    }

    // CTE empty/mismatched conditioning/length.
    let cte_cases = [
        (
            Array2::<f64>::zeros((0, 1)),
            Array2::<f64>::zeros((0, 1)),
            Array2::<f64>::zeros((0, 1)),
        ),
        (
            Array2::<f64>::zeros((1, 1)),
            Array2::<f64>::zeros((1, 1)),
            Array2::<f64>::zeros((1, 1)),
        ),
        (
            Array2::<f64>::zeros((3, 1)),
            Array2::<f64>::zeros((3, 1)),
            Array2::<f64>::zeros((2, 1)),
        ),
        (
            Array2::<f64>::zeros((4, 1)),
            Array2::<f64>::zeros((4, 1)),
            Array2::<f64>::zeros((4, 0)),
        ),
        (
            Array2::<f64>::zeros((4, 1)),
            Array2::<f64>::zeros((4, 1)),
            Array2::<f64>::zeros((4, 2)),
        ),
    ];
    for (source, dest, cond) in &cte_cases {
        let cte = new_kernel_cte!(
            source,
            dest,
            cond,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            "box".to_string(),
            1.0
        );
        assert!(cte.global_value().is_nan());
        let _ = cte.local_values();
    }
    let _ = empty;
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_box_decimal_boundary_f32_documented_limitation() {
    use infomeasure::estimators::LocalValues;
    // CPU f64 matches Python exactly: 0.4 - 0.1 = 0.30000000000000004 > 0.3.
    let est = KernelEntropy::<1>::try_new(Array1::from(vec![0.1, 0.4]), 0.6).unwrap();
    let cpu_local = est.local_values();
    assert_relative_eq!(cpu_local[0], 0.1823215567939546, epsilon = 1e-12);
    assert_relative_eq!(cpu_local[1], 0.1823215567939546, epsilon = 1e-12);

    // GPU evaluates in f32: the rounded subtraction/radius can include the
    // exact boundary neighbor instead. This test documents that known f32
    // limitation without requiring a GPU adapter.
    let f32_r = 0.6_f32 / 2.0;
    let f32_diff = (0.4_f32 - 0.1_f32).abs();
    assert!(f32_diff <= f32_r);
}

// ---------------------------------------------------------------------------
// Gaussian bandwidth scaling parity at extreme data scales
// ---------------------------------------------------------------------------

/// Python reference values for the large-scale 1-D sample
/// `[0, 1e100, 2e100, 3e100]`.
const LARGE_1D: [f64; 4] = [0.0, 1.0e100, 2.0e100, 3.0e100];

#[test]
fn gaussian_extreme_scale_1d_huge_and_normal_bandwidth_matches_python() {
    // Huge finite bandwidth (1e100) with data scale 1e100: `cov * h^2` would
    // overflow before Cholesky, but factoring h out keeps L0 and the density
    // finite. Python density 3.090193616185517e-201, entropy
    // 461.6913699438968.
    let est = KernelEntropy::<1>::try_new_with_kernel_type(
        Array1::from(LARGE_1D.to_vec()),
        "gaussian".to_string(),
        1.0e100,
    )
    .expect("large-scale 1-D Gaussian with h=1e100 must factor unscaled covariance");
    let expected_density = 3.090193616185517e-201;
    assert_array_close(
        est.kde_probability_density().as_slice().unwrap(),
        &[expected_density; 4],
        1e-12,
        0.0,
    );
    assert_relative_eq!(
        est.global_value(),
        461.6913699438968,
        epsilon = 1e-10,
        max_relative = 1e-12
    );
    // Unscaled stored Cholesky factor is finite and the normalization includes
    // bandwidth exactly without intermediate `h^2` overflow.
    let l = est
        .cholesky_factor
        .as_ref()
        .expect("stored Cholesky factor");
    assert!(l.iter().all(|v| v.is_finite()));
    assert!(est.gaussian_normalization_factor().unwrap().is_finite());
    assert_eq!(est.max_eigenvalue, f64::INFINITY);
    // Squared Mahalanobis distance is (diff / (L0 * h))^2.
    assert_relative_eq!(
        est.calculate_mahalanobis_distance(&[0.0], &[1.0e100]),
        6.0e-201,
        epsilon = 1e-214,
        max_relative = 1e-12
    );

    // Normal bandwidth on the same large-scale data (Python density
    // 1.6294729574535097e-101 / 2.149871379919437e-101, entropy
    // 231.93426207209632).
    let normal_bw = KernelEntropy::<1>::try_new_with_kernel_type(
        Array1::from(LARGE_1D.to_vec()),
        "gaussian".to_string(),
        1.0,
    )
    .unwrap();
    assert_array_close(
        normal_bw.kde_probability_density().as_slice().unwrap(),
        &[
            1.6294729574535097e-101,
            2.149871379919437e-101,
            2.149871379919437e-101,
            1.6294729574535097e-101,
        ],
        1e-12,
        0.0,
    );
    assert_relative_eq!(
        normal_bw.global_value(),
        231.93426207209632,
        epsilon = 1e-10,
        max_relative = 1e-12
    );

    // Normal data with a huge bandwidth must also remain finite
    // (Python density 3.090193616185517e-101, entropy 231.43286064449222).
    let normal_data = KernelEntropy::<1>::try_new_with_kernel_type(
        Array1::from(vec![0.0, 1.0, 2.0, 3.0]),
        "gaussian".to_string(),
        1.0e100,
    )
    .unwrap();
    assert_array_close(
        normal_data.kde_probability_density().as_slice().unwrap(),
        &[3.090193616185517e-101; 4],
        1e-12,
        0.0,
    );
    assert_relative_eq!(
        normal_data.global_value(),
        231.43286064449222,
        epsilon = 1e-10,
        max_relative = 1e-12
    );
}

#[test]
fn gaussian_extreme_scale_2d_overflow_and_rank_reduction_match_python() {
    // Reduced-rank 2-D: identical large-scale columns project onto one retained
    // PCA component. Python density 2.1850968611841587e-201, entropy
    // 462.0379435341768.
    let rank1 = array![
        [0.0, 0.0],
        [1.0e100, 1.0e100],
        [2.0e100, 2.0e100],
        [3.0e100, 3.0e100]
    ];
    let est_rank1 = KernelEntropy::<2>::try_new_with_kernel_type(
        rank1.clone(),
        "gaussian".to_string(),
        1.0e100,
    )
    .expect("rank-reduced large-scale Gaussian with h=1e100");
    assert_eq!(est_rank1.gaussian_effective_rank(), 1);
    assert_array_close(
        est_rank1.kde_probability_density().as_slice().unwrap(),
        &[2.1850968611841587e-201; 4],
        1e-11,
        0.0,
    );
    assert_relative_eq!(
        est_rank1.global_value(),
        462.0379435341768,
        epsilon = 1e-10,
        max_relative = 1e-12
    );
    let transform = est_rank1
        .gaussian_transform
        .as_ref()
        .expect("rank-reduced transform");
    assert!(
        transform
            .projected_cholesky
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(transform.normalization_factor.is_finite());
    assert!(transform.normalization_factor > 0.0);

    // Full-rank 2-D with two large-scale independent columns: the scaled
    // normalization exceeds f64 range. Python evaluates in log space and
    // underflows every density to 0.0, yielding entropy 0.0.
    let indep = array![
        [0.0, 0.0],
        [1.0e100, 2.0e100],
        [2.0e100, 1.0e100],
        [3.0e100, 3.0e100]
    ];
    let est_overflow = KernelEntropy::<2>::try_new_with_kernel_type(
        indep.clone(),
        "gaussian".to_string(),
        1.0e100,
    )
    .expect("large-scale 2-D Gaussian must not fail Cholesky");
    assert_eq!(est_overflow.gaussian_effective_rank(), 2);
    assert!(
        est_overflow
            .cholesky_factor
            .as_ref()
            .unwrap()
            .iter()
            .all(|value| value.is_finite())
    );
    let norm = est_overflow
        .gaussian_normalization_factor()
        .expect("valid overflowed normalization");
    assert!(norm.is_infinite() && norm.is_sign_positive());
    assert_array_close(
        est_overflow.kde_probability_density().as_slice().unwrap(),
        &[0.0; 4],
        0.0,
        0.0,
    );
    assert_eq!(est_overflow.global_value(), 0.0);
    assert_eq!(est_overflow.local_values().as_slice().unwrap(), &[0.0; 4]);

    // Same full-rank 2-D data with normal bandwidth 1.0: Python density
    // 5.952583425142816e-202 and entropy 463.3383634703729.
    let est_normal_bw =
        KernelEntropy::<2>::try_new_with_kernel_type(indep.clone(), "gaussian".to_string(), 1.0)
            .unwrap();
    assert_array_close(
        est_normal_bw.kde_probability_density().as_slice().unwrap(),
        &[5.952583425142816e-202; 4],
        1e-11,
        0.0,
    );
    assert_relative_eq!(
        est_normal_bw.global_value(),
        463.3383634703729,
        epsilon = 1e-10,
        max_relative = 1e-12
    );

    // Underflow-safe bandwidth factor: tiny bandwidth 1e-200 on the same
    // large-scale 2-D data expands the density back to finite order 1e198
    // (Python 3.978873577297382e+198). Computing `h^2` first would underflow.
    let est_tiny_bw = KernelEntropy::<2>::try_new_with_kernel_type(
        indep.clone(),
        "gaussian".to_string(),
        1.0e-200,
    )
    .unwrap();
    assert_array_close(
        est_tiny_bw.kde_probability_density().as_slice().unwrap(),
        &[3.978873577297382e198; 4],
        1e-11,
        0.0,
    );
    assert_relative_eq!(
        est_tiny_bw.global_value(),
        -457.2928471712799,
        epsilon = 1e-9,
        max_relative = 1e-11
    );

    // Full-rank 2-D where one column is huge and the other normal
    // (non-collinear): Python density 2.135287630251531e-301 and entropy
    // 692.319511632172. Here the normalization is ~1e300, still finite.
    let mixed = array![[0.0, 0.0], [1.0e100, 1.0], [2.0e100, 1.0], [3.0e100, 0.0]];
    let est_mixed =
        KernelEntropy::<2>::try_new_with_kernel_type(mixed, "gaussian".to_string(), 1.0e100)
            .expect("mixed-scale full-rank 2-D Gaussian");
    assert_eq!(est_mixed.gaussian_effective_rank(), 2);
    assert_array_close(
        est_mixed.kde_probability_density().as_slice().unwrap(),
        &[2.135287630251531e-301; 4],
        1e-11,
        0.0,
    );
    assert_relative_eq!(
        est_mixed.global_value(),
        692.319511632172,
        epsilon = 1e-9,
        max_relative = 1e-12
    );
}

#[test]
fn gaussian_extreme_scale_3d_and_4d_normalization_association_matches_python() {
    // 3-D repro: each `diag(L) * h` is ~5e99 and their product ~1.25e299 is
    // representable, but an unscaled-then-scaled accumulation overflows on the
    // third diagonal before the final 1e-50 factor is applied. Python density
    // 1.649613050930796e-301, entropy 692.5775722453855.
    let d3 = array![
        [0.0, 0.0, 0.0],
        [1.0e150, 0.0, 0.0],
        [0.0, 1.0e150, 0.0],
        [0.0, 0.0, 1.0e150]
    ];
    let est3 =
        KernelEntropy::<3>::try_new_with_kernel_type(d3.clone(), "gaussian".to_string(), 1.0e-50)
            .expect("3-D unscaled covariance Cholesky");
    let norm3 = est3
        .gaussian_normalization_factor()
        .expect("finite 3-D normalization");
    assert!(norm3.is_finite() && norm3 > 0.0);
    assert_array_close(
        est3.kde_probability_density().as_slice().unwrap(),
        &[1.649613050930796e-301; 4],
        1e-11,
        0.0,
    );
    assert_relative_eq!(
        est3.global_value(),
        692.5775722453855,
        epsilon = 1e-9,
        max_relative = 1e-12
    );

    // 3-D same large-scale data with bandwidth 1.0: true scaled normalization
    // overflows, so all densities and entropy are 0.0 as in Python.
    let est3_overflow =
        KernelEntropy::<3>::try_new_with_kernel_type(d3.clone(), "gaussian".to_string(), 1.0)
            .expect("3-D large-scale Gaussian must build without Cholesky failure");
    assert!(
        est3_overflow
            .gaussian_normalization_factor()
            .unwrap()
            .is_infinite()
    );
    assert_array_close(
        est3_overflow.kde_probability_density().as_slice().unwrap(),
        &[0.0; 4],
        0.0,
        0.0,
    );
    assert_eq!(est3_overflow.global_value(), 0.0);

    // 4-D analogous case: `diag(L) * h` is ~5e74 per axis; the direct product
    // is ~6.25e298 finite while sequential unscaled scaling overflows before
    // the last 1e-75 factor. Python density 1.8124884334800563e-301, entropy
    // 692.4834122650096.
    let d4 = array![
        [0.0, 0.0, 0.0, 0.0],
        [1.0e150, 0.0, 0.0, 0.0],
        [0.0, 1.0e150, 0.0, 0.0],
        [0.0, 0.0, 1.0e150, 0.0],
        [0.0, 0.0, 0.0, 1.0e150]
    ];
    let est4 =
        KernelEntropy::<4>::try_new_with_kernel_type(d4.clone(), "gaussian".to_string(), 1.0e-75)
            .expect("4-D unscaled covariance Cholesky");
    let norm4 = est4
        .gaussian_normalization_factor()
        .expect("finite 4-D normalization");
    assert!(norm4.is_finite() && norm4 > 0.0);
    assert_array_close(
        est4.kde_probability_density().as_slice().unwrap(),
        &[1.8124884334800563e-301; 5],
        1e-11,
        0.0,
    );
    assert_relative_eq!(
        est4.global_value(),
        692.4834122650096,
        epsilon = 1e-9,
        max_relative = 1e-12
    );

    // 4-D large-scale data with bandwidth 0.7 overflows normalization as in
    // Python: zero densities and zero entropy.
    let est4_overflow =
        KernelEntropy::<4>::try_new_with_kernel_type(d4, "gaussian".to_string(), 0.7)
            .expect("4-D large-scale Gaussian must build");
    assert!(
        est4_overflow
            .gaussian_normalization_factor()
            .unwrap()
            .is_infinite()
    );
    assert_eq!(est4_overflow.global_value(), 0.0);

    // Normal 3-D data at non-unit bandwidths stays parity-exact.
    let normal3 = array![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ];
    for (bw, expected_density, expected_entropy) in [
        (0.7, 0.48410094578872276, 0.7254618283331237),
        (2.0, 0.04984098927006373, 2.998917555782115),
    ] {
        let est = KernelEntropy::<3>::try_new_with_kernel_type(
            normal3.clone(),
            "gaussian".to_string(),
            bw,
        )
        .unwrap();
        assert_array_close(
            est.kde_probability_density().as_slice().unwrap(),
            &[expected_density; 4],
            1e-11,
            0.0,
        );
        assert_relative_eq!(
            est.global_value(),
            expected_entropy,
            epsilon = 1e-10,
            max_relative = 1e-12
        );
    }
}

#[test]
fn deferred_invalid_compatibility_estimator_preserves_nan_local_values() {
    for est in [
        KernelEntropy::<1>::new_with_kernel_type(
            Array1::from(vec![0.0, 1.0]),
            "invalid".to_string(),
            1.0,
        ),
        KernelEntropy::<1>::new_with_kernel_type(
            Array1::from(vec![0.0, 1.0]),
            "gaussian".to_string(),
            0.0,
        ),
        KernelEntropy::<1>::new_with_kernel_type(
            Array1::from(vec![0.0, 0.0]),
            "gaussian".to_string(),
            1.0,
        ),
    ] {
        assert!(est.validation_error.is_some());
        assert!(est.kde_probability_density().iter().all(|v| v.is_nan()));
        assert!(est.local_values().iter().all(|v| v.is_nan()));
        assert!(est.box_kernel_local_values().iter().all(|v| v.is_nan()));
        assert!(
            est.gaussian_kernel_local_values()
                .iter()
                .all(|v| v.is_nan())
        );
        assert!(est.global_value().is_nan());
    }
}

#[test]
fn gaussian_extreme_scale_cross_and_self_match_python() {
    // 1-D cross-entropy with Q large-scale h=1e100 and P query points spanning
    // the distribution: every query density is 3.090193616185517e-201 and the
    // cross-entropy equals the Python reference 461.6913699438968.
    let q = array![[0.0_f64], [1.0e100], [2.0e100], [3.0e100]];
    let p = array![[0.0_f64], [0.5e100], [1.0e100], [5.0e100]];
    let q_est =
        KernelEntropy::<1>::try_new_with_kernel_type(q, "gaussian".to_string(), 1.0e100).unwrap();
    assert_array_close(
        q_est
            .try_evaluate_density_at_points(&p)
            .unwrap()
            .as_slice()
            .unwrap(),
        &[3.090193616185517e-201; 4],
        1e-12,
        0.0,
    );
    assert_relative_eq!(
        q_est.try_cross_entropy_at_points(&p).unwrap(),
        461.6913699438968,
        epsilon = 1e-10,
        max_relative = 1e-12
    );
    // Trait cross-entropy path uses the same stored whitened evaluation.
    let p_est = KernelEntropy::<1>::try_new_with_kernel_type(
        Array1::from(LARGE_1D.to_vec()),
        "gaussian".to_string(),
        1.0e100,
    )
    .unwrap();
    assert_relative_eq!(
        p_est.cross_entropy(&q_est),
        461.6913699438968,
        epsilon = 1e-10,
        max_relative = 1e-12
    );

    // Rank-reduced 2-D cross-entropy, Python reference 462.0379435341768.
    let q2 = array![
        [0.0_f64, 0.0],
        [1.0e100, 1.0e100],
        [2.0e100, 2.0e100],
        [3.0e100, 3.0e100]
    ];
    let p2 = array![
        [0.0_f64, 0.0],
        [0.5e100, 0.5e100],
        [1.0e100, 1.0e100],
        [5.0e100, 5.0e100]
    ];
    let q2_est =
        KernelEntropy::<2>::try_new_with_kernel_type(q2, "gaussian".to_string(), 1.0e100).unwrap();
    assert_eq!(q2_est.gaussian_effective_rank(), 1);
    assert_array_close(
        q2_est
            .try_evaluate_density_at_points(&p2)
            .unwrap()
            .as_slice()
            .unwrap(),
        &[2.1850968611841587e-201; 4],
        1e-11,
        0.0,
    );
    assert_relative_eq!(
        q2_est.try_cross_entropy_at_points(&p2).unwrap(),
        462.0379435341768,
        epsilon = 1e-10,
        max_relative = 1e-12
    );

    // Overflowed normalization gives zero query density and zero
    // cross-entropy (Python maps zero densities to zero log contribution).
    let q_overflow = array![
        [0.0_f64, 0.0],
        [1.0e100, 2.0e100],
        [2.0e100, 1.0e100],
        [3.0e100, 3.0e100]
    ];
    let q_overflow_est = KernelEntropy::<2>::try_new_with_kernel_type(
        q_overflow.clone(),
        "gaussian".to_string(),
        1.0e100,
    )
    .unwrap();
    assert_array_close(
        q_overflow_est
            .try_evaluate_density_at_points(&q_overflow)
            .unwrap()
            .as_slice()
            .unwrap(),
        &[0.0; 4],
        0.0,
        0.0,
    );
    assert_eq!(
        q_overflow_est
            .try_cross_entropy_at_points(&q_overflow)
            .unwrap(),
        0.0
    );
}

#[test]
fn box_extreme_scale_unaffected_by_gaussian_factoring() {
    // Box kernel counts only self within radius h/2: density = 1/(4*h).
    // Python 1-D reference density 2.5e-101, entropy 231.64480366052445.
    let est1 = KernelEntropy::<1>::try_new(Array1::from(LARGE_1D.to_vec()), 1.0e100).unwrap();
    assert_array_close(
        est1.kde_probability_density().as_slice().unwrap(),
        &[2.5e-101; 4],
        1e-14,
        0.0,
    );
    assert_relative_eq!(
        est1.global_value(),
        231.64480366052445,
        epsilon = 1e-10,
        max_relative = 1e-12
    );

    // Python 2-D reference density 2.5e-201, entropy 461.90331295992905.
    let indep = array![
        [0.0, 0.0],
        [1.0e100, 2.0e100],
        [2.0e100, 1.0e100],
        [3.0e100, 3.0e100]
    ];
    let est2 = KernelEntropy::<2>::try_new(indep, 1.0e100).unwrap();
    assert_array_close(
        est2.kde_probability_density().as_slice().unwrap(),
        &[2.5e-201; 4],
        1e-14,
        0.0,
    );
    assert_relative_eq!(
        est2.global_value(),
        461.90331295992905,
        epsilon = 1e-10,
        max_relative = 1e-12
    );
}

#[cfg(feature = "gpu")]
#[test]
fn gaussian_extreme_scale_gpu_falls_back_to_finite_cpu_density() {
    // Above the Gaussian GPU gate, the normalization and whitened scale exceed
    // f32 range for this model; the GPU job must decline and the CPU path must
    // return the same finite f64 result as force_cpu. If no adapter is present
    // the default path already uses CPU and still matches.
    let mut data = Vec::with_capacity(1200);
    for i in 0..300 {
        for &x in &LARGE_1D {
            data.push(x + i as f64 * 1.0e94);
        }
    }
    let default_est = KernelEntropy::<1>::try_new_with_kernel_type(
        Array1::from(data.clone()),
        "gaussian".to_string(),
        1.0e100,
    )
    .unwrap();
    let mut cpu_est = KernelEntropy::<1>::try_new_with_kernel_type(
        Array1::from(data),
        "gaussian".to_string(),
        1.0e100,
    )
    .unwrap();
    cpu_est.set_force_cpu(true);
    let via_default = default_est.kde_probability_density();
    let via_cpu = cpu_est.kde_probability_density();
    assert!(via_cpu.iter().all(|v| v.is_finite()));
    for (a, b) in via_default.iter().zip(via_cpu.iter()) {
        assert_relative_eq!(*a, *b, epsilon = 1e-12, max_relative = 1e-12);
    }
}

#[test]
fn gaussian_extreme_scale_normalization_underflow_matches_python() {
    // Small-scale 2-D data with bandwidth 1e-200 underflows the scaled
    // normalization to zero. Python/SciPy returns NaN densities and the
    // entropy estimator maps NaN local contributions to 0.0.
    let data = array![[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]];
    let est = KernelEntropy::<2>::try_new_with_kernel_type(data, "gaussian".to_string(), 1.0e-200)
        .expect("unscaled Cholesky succeeds even when bandwidth scaling underflows");
    let densities = est.kde_probability_density();
    assert!(
        densities.iter().all(|v| v.is_nan()),
        "densities={densities:?} norm={:?}",
        est.gaussian_normalization_factor()
    );
    assert_eq!(est.global_value(), 0.0);
    assert_eq!(est.local_values().as_slice().unwrap(), &[0.0; 4]);
    let p = array![[0.0_f64, 0.0], [1.0, 1.0]];
    assert_eq!(est.try_cross_entropy_at_points(&p).unwrap(), 0.0);
}
