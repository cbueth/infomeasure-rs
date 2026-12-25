// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Focused core parity tests for Rényi/Tsallis edge cases.
//!
//! Expected values were generated with the Python reference at
//! `all/feat/rust-backend` `34b873f`
//! (`infomeasure/estimators/utils/exponential_family.py`,
//! `estimators/entropy/{renyi,tsallis}.py`). They cover duplicate/constant
//! radii, unequal P/Q cross-entropy lengths (including `len(P) < k <= len(Q)`),
//! exact `q == 1` / `q == k+1` branch boundaries, and branch-dependent base
//! scaling.

use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, array};
use rstest::rstest;

use infomeasure::estimators::approaches::expfam::renyi::RenyiEntropy;
use infomeasure::estimators::approaches::expfam::tsallis::TsallisEntropy;
use infomeasure::estimators::traits::{CrossEntropy, GlobalValue};

fn assert_f64(actual: f64, expected: f64) {
    assert_abs_diff_eq!(actual, expected, epsilon = 1e-10);
}

fn duplicate_input() -> Array2<f64> {
    Array1::from(vec![1.0, 1.0, 1.0, 2.0, 2.0])
        .into_shape_with_order((5, 1))
        .unwrap()
}

fn constant_input() -> Array2<f64> {
    Array1::from(vec![1.0; 5])
        .into_shape_with_order((5, 1))
        .unwrap()
}

fn boundary_input() -> Array2<f64> {
    Array1::from(vec![0.0, 1.0, 3.0, 6.0, 10.0, 15.0])
        .into_shape_with_order((6, 1))
        .unwrap()
}

/// Query P has 4 points, reference Q has 8 points.
fn unequal_short_query() -> (Array2<f64>, Array2<f64>) {
    let p = Array1::from(vec![0.0, 1.0, 2.0, 3.0])
        .into_shape_with_order((4, 1))
        .unwrap();
    let q = Array1::from(vec![0.1, 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1])
        .into_shape_with_order((8, 1))
        .unwrap();
    (p, q)
}

/// Query P has 8 points, reference Q has 4 points.
fn unequal_long_query() -> (Array2<f64>, Array2<f64>) {
    let p = Array1::from(vec![0.2, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2])
        .into_shape_with_order((8, 1))
        .unwrap();
    let q = Array1::from(vec![0.15, 1.15, 2.15, 3.15])
        .into_shape_with_order((4, 1))
        .unwrap();
    (p, q)
}

#[rstest]
#[case(1, 1.0, 0.0)]
#[case(2, 1.0, 0.6626628826325475)]
#[case(3, 1.0, 1.156657206581369)]
#[case(2, 0.5, -0.3225056630143124)]
#[case(2, 2.0, 2.995732273553991)]
fn renyi_global_duplicate_radii_match_python(
    #[case] k: usize,
    #[case] alpha: f64,
    #[case] expected: f64,
) {
    let est = RenyiEntropy::<1>::new(duplicate_input(), k, alpha, 0.0);
    assert_f64(est.global_value(), expected);
}

#[rstest]
#[case(1, 1.0, 0.0)]
#[case(2, 1.0, 0.0)]
#[case(3, 1.0, 0.0)]
#[case(2, 2.0, 0.0)]
fn renyi_global_constant_radii_match_python(
    #[case] k: usize,
    #[case] alpha: f64,
    #[case] expected: f64,
) {
    let est = RenyiEntropy::<1>::new(constant_input(), k, alpha, 0.0);
    assert_f64(est.global_value(), expected);
}

#[rstest]
#[case(1, 1.0, 0.0)]
#[case(2, 1.0, 0.6626628826325475)]
#[case(3, 1.0, 1.156657206581369)]
#[case(2, 0.5, -0.29784627028722044)]
#[case(2, 2.0, 0.95)]
fn tsallis_global_duplicate_radii_match_python(
    #[case] k: usize,
    #[case] q: f64,
    #[case] expected: f64,
) {
    let est = TsallisEntropy::<1>::new(duplicate_input(), k, q, 0.0);
    assert_f64(est.global_value(), expected);
}

#[rstest]
#[case(1, 1.0, 0.0)]
#[case(2, 1.0, 0.0)]
#[case(3, 1.0, 0.0)]
#[case(2, 2.0, 0.0)]
fn tsallis_global_constant_radii_match_python(
    #[case] k: usize,
    #[case] q: f64,
    #[case] expected: f64,
) {
    let est = TsallisEntropy::<1>::new(constant_input(), k, q, 0.0);
    assert_f64(est.global_value(), expected);
}

#[rstest]
#[case(1.0, 3.227022192693308)]
#[case(3.0, 0.0)]
#[case(3.0 - 1e-13, 18.431975126198985)]
fn renyi_global_exact_branch_boundaries_match_python(#[case] alpha: f64, #[case] expected: f64) {
    let est = RenyiEntropy::<1>::new(boundary_input(), 2, alpha, 0.0);
    assert_f64(est.global_value(), expected);
}

#[test]
fn renyi_global_near_one_uses_general_branch_not_shannon() {
    let shannon = RenyiEntropy::<1>::new(boundary_input(), 2, 1.0, 0.0).global_value();
    for alpha in [1.0 + 1e-13, 1.0 - 1e-13] {
        let value = RenyiEntropy::<1>::new(boundary_input(), 2, alpha, 0.0).global_value();
        assert!(value.is_finite(), "alpha={alpha}");
        assert_ne!(
            value.to_bits(),
            shannon.to_bits(),
            "alpha={alpha} must take the general branch, not the exact Shannon branch"
        );
    }
}

#[test]
fn renyi_global_near_k_plus_one_above_and_domain_are_nan() {
    // Python takes the general branch for q = k+1 +/- eps and yields NaN for
    // q > k+1 non-integer (negative gamma base with fractional power).
    for alpha in [3.0 + 1e-13, 3.5] {
        let est = RenyiEntropy::<1>::new(boundary_input(), 2, alpha, 0.0);
        assert!(est.global_value().is_nan(), "alpha={alpha}");
    }
}

#[rstest]
#[case(1.0, 3.227022192693308)]
#[case(3.0, 0.0)]
#[case(3.0 - 1e-13, 0.500000000000025)]
fn tsallis_global_exact_branch_boundaries_match_python(#[case] q: f64, #[case] expected: f64) {
    let est = TsallisEntropy::<1>::new(boundary_input(), 2, q, 0.0);
    assert_f64(est.global_value(), expected);
}

#[test]
fn tsallis_global_near_one_uses_general_branch_not_shannon() {
    let shannon = TsallisEntropy::<1>::new(boundary_input(), 2, 1.0, 0.0).global_value();
    for q in [1.0 + 1e-13, 1.0 - 1e-13] {
        let value = TsallisEntropy::<1>::new(boundary_input(), 2, q, 0.0).global_value();
        assert!(value.is_finite(), "q={q}");
        assert_ne!(
            value.to_bits(),
            shannon.to_bits(),
            "q={q} must take the general branch, not the exact Shannon branch"
        );
    }
}

#[test]
fn tsallis_global_near_k_plus_one_above_and_domain_are_nan() {
    for q in [3.0 + 1e-13, 3.5] {
        let est = TsallisEntropy::<1>::new(boundary_input(), 2, q, 0.0);
        assert!(est.global_value().is_nan(), "q={q}");
    }
}

#[rstest]
#[case(2, 1.0, 2.2946115453490257)]
#[case(2, 0.5, 2.149949083558469)]
#[case(2, 2.0, 2.713748222216848)]
#[case(4, 0.5, 2.248410056665195)]
#[case(6, 1.0, 2.375556144288998)]
#[case(6, 0.5, 2.344414932979177)]
#[case(6, 2.0, 2.447440086848533)]
fn renyi_cross_unequal_short_query_matches_python(
    #[case] k: usize,
    #[case] alpha: f64,
    #[case] expected: f64,
) {
    let (p, q) = unequal_short_query();
    // k=6 exceeds len(P)=4 but satisfies len(P) < k <= len(Q)=8.
    let est_p = RenyiEntropy::<1>::new(p, k, alpha, 0.0);
    let est_q = RenyiEntropy::<1>::new(q, k, alpha, 0.0);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[rstest]
#[case(2, 1.0, 2.2946115453490257)]
#[case(2, 0.5, 3.85983661815417)]
#[case(2, 2.0, 0.9337121212121212)]
#[case(4, 0.5, 4.15553827370693)]
#[case(6, 1.0, 2.375556144288998)]
#[case(6, 0.5, 4.458225870649319)]
#[case(6, 2.0, 0.9134852264245995)]
fn tsallis_cross_unequal_short_query_matches_python(
    #[case] k: usize,
    #[case] q: f64,
    #[case] expected: f64,
) {
    let (p, q_data) = unequal_short_query();
    let est_p = TsallisEntropy::<1>::new(p, k, q, 0.0);
    let est_q = TsallisEntropy::<1>::new(q_data, k, q, 0.0);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[rstest]
#[case(1, 1.0, 1.5688521234365644)]
#[case(1, 2.0, 0.0)]
#[case(3, 1.0, 2.0837265167229466)]
#[case(4, 0.5, 2.0996826476267545)]
#[case(4, 2.0, 2.1766917416109837)]
fn renyi_cross_unequal_long_query_matches_python(
    #[case] k: usize,
    #[case] alpha: f64,
    #[case] expected: f64,
) {
    let (p, q) = unequal_long_query();
    let est_p = RenyiEntropy::<1>::new(p, k, alpha, 0.0);
    let est_q = RenyiEntropy::<1>::new(q, k, alpha, 0.0);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[rstest]
#[case(1, 1.0, 1.5688521234365644)]
#[case(1, 2.0, 0.0)]
#[case(3, 1.0, 2.0837265167229466)]
#[case(4, 0.5, 3.7143954257086147)]
#[case(4, 2.0, 0.8865838794891048)]
fn tsallis_cross_unequal_long_query_matches_python(
    #[case] k: usize,
    #[case] q: f64,
    #[case] expected: f64,
) {
    let (p, q_data) = unequal_long_query();
    let est_p = TsallisEntropy::<1>::new(p, k, q, 0.0);
    let est_q = TsallisEntropy::<1>::new(q_data, k, q, 0.0);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[rstest]
#[case(1.0, 2.2946115453490257)]
#[case(3.0, 0.0)]
#[case(3.0 - 1e-13, 17.677561281901273)]
fn renyi_cross_exact_branch_boundaries_match_python(#[case] alpha: f64, #[case] expected: f64) {
    let (p, q) = unequal_short_query();
    let est_p = RenyiEntropy::<1>::new(p, 2, alpha, 0.0);
    let est_q = RenyiEntropy::<1>::new(q, 2, alpha, 0.0);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[test]
fn renyi_cross_near_one_uses_general_branch_not_shannon() {
    let (p, q) = unequal_short_query();
    let shannon = {
        let est_p = RenyiEntropy::<1>::new(p.clone(), 2, 1.0, 0.0);
        let est_q = RenyiEntropy::<1>::new(q.clone(), 2, 1.0, 0.0);
        est_p.cross_entropy(&est_q)
    };
    for alpha in [1.0 + 1e-13, 1.0 - 1e-13] {
        let est_p = RenyiEntropy::<1>::new(p.clone(), 2, alpha, 0.0);
        let est_q = RenyiEntropy::<1>::new(q.clone(), 2, alpha, 0.0);
        let value = est_p.cross_entropy(&est_q);
        assert!(value.is_finite(), "alpha={alpha}");
        assert_ne!(
            value.to_bits(),
            shannon.to_bits(),
            "alpha={alpha} must take the general branch, not the exact Shannon branch"
        );
    }
}

#[test]
fn renyi_cross_near_k_plus_one_above_and_domain_are_nan() {
    let (p, q) = unequal_short_query();
    for alpha in [3.0 + 1e-13, 3.5] {
        let est_p = RenyiEntropy::<1>::new(p.clone(), 2, alpha, 0.0);
        let est_q = RenyiEntropy::<1>::new(q.clone(), 2, alpha, 0.0);
        assert!(est_p.cross_entropy(&est_q).is_nan(), "alpha={alpha}");
    }
}

#[rstest]
#[case(1.0, 2.2946115453490257)]
#[case(3.0, 0.0)]
#[case(3.0 - 1e-13, 0.5000000000000248)]
fn tsallis_cross_exact_branch_boundaries_match_python(#[case] q: f64, #[case] expected: f64) {
    let (p, q_data) = unequal_short_query();
    let est_p = TsallisEntropy::<1>::new(p, 2, q, 0.0);
    let est_q = TsallisEntropy::<1>::new(q_data, 2, q, 0.0);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[test]
fn tsallis_cross_near_one_uses_general_branch_not_shannon() {
    let (p, q) = unequal_short_query();
    let shannon = {
        let est_p = TsallisEntropy::<1>::new(p.clone(), 2, 1.0, 0.0);
        let est_q = TsallisEntropy::<1>::new(q.clone(), 2, 1.0, 0.0);
        est_p.cross_entropy(&est_q)
    };
    for value in [1.0 + 1e-13, 1.0 - 1e-13] {
        let est_p = TsallisEntropy::<1>::new(p.clone(), 2, value, 0.0);
        let est_q = TsallisEntropy::<1>::new(q.clone(), 2, value, 0.0);
        let actual = est_p.cross_entropy(&est_q);
        assert!(actual.is_finite(), "q={value}");
        assert_ne!(
            actual.to_bits(),
            shannon.to_bits(),
            "q={value} must take the general branch, not the exact Shannon branch"
        );
    }
}

#[test]
fn tsallis_cross_near_k_plus_one_above_and_domain_are_nan() {
    let (p, q) = unequal_short_query();
    for value in [3.0 + 1e-13, 3.5] {
        let est_p = TsallisEntropy::<1>::new(p.clone(), 2, value, 0.0);
        let est_q = TsallisEntropy::<1>::new(q.clone(), 2, value, 0.0);
        assert!(est_p.cross_entropy(&est_q).is_nan(), "q={value}");
    }
}

#[rstest]
#[case(1.0, 4.655608914237264, 1.4014779312660357)]
#[case(0.5, 4.527880046181905, 1.363027710669166)]
#[case(2.0, 5.117972921807591, 1.5406633664601121)]
fn renyi_base_scaling_matches_python(#[case] alpha: f64, #[case] base2: f64, #[case] base10: f64) {
    let est2 = RenyiEntropy::<1>::new(boundary_input(), 2, alpha, 0.0).with_base(2.0);
    let est10 = RenyiEntropy::<1>::new(boundary_input(), 2, alpha, 0.0).with_base(10.0);
    assert_f64(est2.global_value(), base2);
    assert_f64(est10.global_value(), base10);
}

#[rstest]
#[case(1.0, 4.655608914237264, 1.4014779312660357)]
#[case(0.5, 7.606028061853056, 7.606028061853056)]
#[case(2.0, 0.9712037037037037, 0.9712037037037037)]
fn tsallis_base_scaling_matches_python(#[case] q: f64, #[case] base2: f64, #[case] base10: f64) {
    let est2 = TsallisEntropy::<1>::new(boundary_input(), 2, q, 0.0).with_base(2.0);
    let est10 = TsallisEntropy::<1>::new(boundary_input(), 2, q, 0.0).with_base(10.0);
    assert_f64(est2.global_value(), base2);
    assert_f64(est10.global_value(), base10);
}

#[test]
fn tsallis_general_cross_ignores_base_like_python() {
    let (p, q) = unequal_short_query();
    let natural = {
        let est_p = TsallisEntropy::<1>::new(p.clone(), 2, 0.5, 0.0);
        let est_q = TsallisEntropy::<1>::new(q.clone(), 2, 0.5, 0.0);
        est_p.cross_entropy(&est_q)
    };
    for base in [2.0, 10.0] {
        let est_p = TsallisEntropy::<1>::new(p.clone(), 2, 0.5, 0.0).with_base(base);
        let est_q = TsallisEntropy::<1>::new(q.clone(), 2, 0.5, 0.0).with_base(base);
        assert_f64(est_p.cross_entropy(&est_q), natural);
    }
}

#[test]
fn renyi_cross_unequal_2d_matches_python() {
    let p: Array2<f64> = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    let q: Array2<f64> = array![
        [0.1, 0.1],
        [1.1, 1.1],
        [2.1, 2.1],
        [3.1, 3.1],
        [4.1, 4.1],
        [5.1, 5.1]
    ];
    // k=5 exceeds len(P)=4 and is <= len(Q)=6; valid for cross-entropy.
    for (alpha, expected) in [
        (1.0, 4.136650754535658),
        (0.5, 4.164754249656977),
        (2.0, 4.112423263051721),
    ] {
        let est_p = RenyiEntropy::<2>::new(p.clone(), 5, alpha, 0.0);
        let est_q = RenyiEntropy::<2>::new(q.clone(), 5, alpha, 0.0);
        assert_f64(est_p.cross_entropy(&est_q), expected);
    }
}

#[test]
fn tsallis_cross_unequal_2d_matches_python() {
    let p: Array2<f64> = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    let q: Array2<f64> = array![
        [0.1, 0.1],
        [1.1, 1.1],
        [2.1, 2.1],
        [3.1, 3.1],
        [4.1, 4.1],
        [5.1, 5.1]
    ];
    for (value, expected) in [
        (1.0, 4.136650754535658),
        (0.5, 14.047038339076224),
        (2.0, 0.9836319376914697),
    ] {
        let est_p = TsallisEntropy::<2>::new(p.clone(), 5, value, 0.0);
        let est_q = TsallisEntropy::<2>::new(q.clone(), 5, value, 0.0);
        assert_f64(est_p.cross_entropy(&est_q), expected);
    }
}

#[test]
fn renyi_from_rows_matches_individual_datasets() {
    let data: Array2<f64> = array![
        [1.0, 1.0, 1.0, 2.0, 2.0],
        [0.0, 1.0, 3.0, 6.0, 10.0],
        [2.0, 1.5, 0.5, 4.0, 3.0]
    ];
    let batch = RenyiEntropy::<1>::from_rows(data.clone(), 2, 1.0, 0.0);
    assert_eq!(batch.len(), data.nrows());
    for (i, row) in data.rows().into_iter().enumerate() {
        let single = RenyiEntropy::<1>::new_1d(row.to_owned(), 2, 1.0, 0.0);
        assert_f64(batch[i].global_value(), single.global_value());
    }
}

#[test]
fn renyi_from_rows_flattened_k2_matches_individual_datasets() {
    let data: Array2<f64> = array![
        [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        [0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 3.5, 3.5]
    ];
    let batch = RenyiEntropy::<2>::from_rows(data.clone(), 2, 0.5, 0.0);
    for (i, row) in data.rows().into_iter().enumerate() {
        let single = RenyiEntropy::<2>::new(
            row.to_owned().into_shape_with_order((4, 2)).unwrap(),
            2,
            0.5,
            0.0,
        );
        assert_f64(batch[i].global_value(), single.global_value());
    }
}

#[test]
fn tsallis_from_rows_matches_individual_datasets() {
    let data: Array2<f64> = array![
        [1.0, 1.0, 1.0, 2.0, 2.0],
        [0.0, 1.0, 3.0, 6.0, 10.0],
        [2.0, 1.5, 0.5, 4.0, 3.0]
    ];
    let batch = TsallisEntropy::<1>::from_rows(data.clone(), 2, 1.0, 0.0);
    assert_eq!(batch.len(), data.nrows());
    for (i, row) in data.rows().into_iter().enumerate() {
        let single = TsallisEntropy::<1>::new_1d(row.to_owned(), 2, 1.0, 0.0);
        assert_f64(batch[i].global_value(), single.global_value());
    }
}

#[test]
fn tsallis_from_rows_flattened_k2_matches_individual_datasets() {
    let data: Array2<f64> = array![
        [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        [0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 3.5, 3.5]
    ];
    let batch = TsallisEntropy::<2>::from_rows(data.clone(), 2, 0.5, 0.0);
    for (i, row) in data.rows().into_iter().enumerate() {
        let single = TsallisEntropy::<2>::new(
            row.to_owned().into_shape_with_order((4, 2)).unwrap(),
            2,
            0.5,
            0.0,
        );
        assert_f64(batch[i].global_value(), single.global_value());
    }
}

#[test]
fn renyi_from_rows_empty_batch_returns_empty_vec() {
    let empty: Array2<f64> = Array2::zeros((0, 0));
    let batch = RenyiEntropy::<1>::from_rows(empty, 2, 1.0, 0.0);
    assert!(batch.is_empty());
}

#[test]
fn tsallis_from_rows_empty_batch_returns_empty_vec() {
    let empty: Array2<f64> = Array2::zeros((0, 0));
    let batch = TsallisEntropy::<1>::from_rows(empty, 2, 1.0, 0.0);
    assert!(batch.is_empty());
}

#[test]
#[should_panic(expected = "k must be >= 1")]
fn renyi_new_rejects_zero_k() {
    let _ = RenyiEntropy::<1>::new(boundary_input(), 0, 1.0, 0.0);
}

#[test]
#[should_panic(expected = "k must be >= 1")]
fn tsallis_new_rejects_zero_k() {
    let _ = TsallisEntropy::<1>::new(boundary_input(), 0, 1.0, 0.0);
}

#[test]
#[should_panic(expected = "k must be <= N-1")]
fn renyi_self_query_k_too_large_panics_on_compute() {
    let est = RenyiEntropy::<1>::new(boundary_input(), 6, 1.0, 0.0);
    let _ = est.global_value();
}

#[test]
#[should_panic(expected = "k must be <= N")]
fn renyi_cross_k_larger_than_reference_panics_cleanly() {
    let (p, q) = unequal_long_query();
    let est_p = RenyiEntropy::<1>::new(p, 5, 1.0, 0.0);
    let est_q = RenyiEntropy::<1>::new(q, 5, 1.0, 0.0);
    let _ = est_p.cross_entropy(&est_q);
}

#[test]
#[should_panic(expected = "k must be <= N")]
fn tsallis_cross_k_larger_than_reference_panics_cleanly() {
    let (p, q) = unequal_long_query();
    let est_p = TsallisEntropy::<1>::new(p, 5, 1.0, 0.0);
    let est_q = TsallisEntropy::<1>::new(q, 5, 1.0, 0.0);
    let _ = est_p.cross_entropy(&est_q);
}
