// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Focused core parity tests for Kozachenko-Leonenko edge cases.
//!
//! Expected values were generated with the Python reference at
//! `all/feat/rust-backend` `34b873f`
//! (`infomeasure/estimators/entropy/kozachenko_leonenko.py`) plus the
//! cross-entropy normalization update: the positive-distance sum is averaged
//! over the query cloud size N = len(P), while digamma(M) provides the
//! finite-sample correction and the unit-ball term depends only on dimension
//! and metric. They cover duplicate/zero-distance local/global semantics,
//! constant data, unequal P/Q cross-entropy in both directions, small/empty N
//! and k bounds, base scaling, and both metrics.

use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, array};
use rstest::rstest;

use infomeasure::estimators::KsgType;
use infomeasure::estimators::approaches::expfam::kozachenko_leonenko::KozachenkoLeonenkoEntropy;
use infomeasure::estimators::traits::{CrossEntropy, GlobalValue, LocalValues};

fn assert_f64(actual: f64, expected: f64) {
    assert_abs_diff_eq!(actual, expected, epsilon = 1e-10);
}

fn assert_local(actual: &Array1<f64>, expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a == e || (a.is_nan() && e.is_nan()) {
            continue;
        }
        assert!(
            (a - e).abs() <= 1e-10,
            "local[{i}] mismatch: actual={a}, expected={e}"
        );
    }
}

fn duplicate_input() -> Array2<f64> {
    array![[1.0], [1.0], [1.0], [2.0], [2.0]]
}

fn constant_input(n: usize) -> Array2<f64> {
    Array2::from_elem((n, 1), 1.0)
}

fn unequal_short_query() -> (Array2<f64>, Array2<f64>) {
    let p = array![[0.0], [1.0], [2.0], [3.0]];
    let q = array![[0.1], [1.1], [2.1], [3.1], [4.1], [5.1], [6.1], [7.1]];
    (p, q)
}

fn unequal_long_query() -> (Array2<f64>, Array2<f64>) {
    let p = array![[0.2], [1.2], [2.2], [3.2], [4.2], [5.2], [6.2], [7.2]];
    let q = array![[0.15], [1.15], [2.15], [3.15]];
    (p, q)
}

#[rstest]
#[case(1, 0.0)]
#[case(2, 0.0)]
fn kl_global_constant_zero_distance_matches_python(#[case] k: usize, #[case] expected: f64) {
    let est = KozachenkoLeonenkoEntropy::<1>::new(constant_input(5), k, 0.0).with_chebyshev(false);
    assert_f64(est.global_value(), expected);
    assert_local(&est.local_values(), &[0.0; 5]);
}

#[rstest]
#[case(1, 0.0, &[0.0, 0.0, 0.0, 0.0, 0.0])]
#[case(2, 0.7105922055573114, &[0.0, 0.0, 0.0, 1.7764805138932784, 1.7764805138932784])]
#[case(3, 1.2764805138932784, &[1.2764805138932784; 5])]
fn kl_global_duplicate_zero_distance_matches_python(
    #[case] k: usize,
    #[case] expected: f64,
    #[case] expected_local: &[f64],
) {
    let est = KozachenkoLeonenkoEntropy::<1>::new(duplicate_input(), k, 0.0).with_chebyshev(false);
    assert_f64(est.global_value(), expected);
    assert_local(&est.local_values(), expected_local);
    // Python's global value is the full-N mean including zero local terms.
    assert_f64(est.local_values().mean().unwrap(), expected);
}

#[test]
fn kl_global_duplicate_ksg_type2_matches_python() {
    let est = KozachenkoLeonenkoEntropy::<1>::new(duplicate_input(), 2, 0.0)
        .with_type(KsgType::Type2)
        .with_chebyshev(false);
    assert_f64(est.global_value(), 0.9105922055573114);
    assert_local(
        &est.local_values(),
        &[0.0, 0.0, 0.0, 2.2764805138932784, 2.2764805138932784],
    );
}

#[rstest]
#[case(true, 1, 0.6939255388906448, 3.469627694453224)]
#[case(true, 2, 2.469627694453224, 2.469627694453224)]
#[case(false, 1, 0.7842420799485358, 3.921210399742679)]
#[case(false, 2, 2.921210399742679, 2.921210399742679)]
fn kl_global_2d_duplicates_both_metrics_match_python(
    #[case] use_chebyshev: bool,
    #[case] k: usize,
    #[case] expected_global: f64,
    #[case] expected_positive_local: f64,
) {
    let data: Array2<f64> = array![[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [2.0, 2.0]];
    let est = KozachenkoLeonenkoEntropy::<2>::new(data, k, 0.0).with_chebyshev(use_chebyshev);
    assert_f64(est.global_value(), expected_global);
    let local = est.local_values();
    assert_eq!(local.len(), 5);
    if k == 1 {
        assert_local(&local, &[expected_positive_local, 0.0, 0.0, 0.0, 0.0]);
    } else {
        assert_local(&local, &[expected_positive_local; 5]);
    }
    assert_f64(local.mean().unwrap(), expected_global);
}

#[rstest]
#[case(true, 2, 2.5592420108686467)]
#[case(true, 5, 3.5994262484499497)]
#[case(false, 2, 3.010824716158102)]
#[case(false, 5, 4.051008953739403)]
fn kl_cross_unequal_2d_matches_python(
    #[case] use_chebyshev: bool,
    #[case] k: usize,
    #[case] expected: f64,
) {
    let p: Array2<f64> = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    let q: Array2<f64> = array![
        [0.1, 0.1],
        [1.1, 1.1],
        [2.1, 2.1],
        [3.1, 3.1],
        [4.1, 4.1],
        [5.1, 5.1]
    ];
    let est_p = KozachenkoLeonenkoEntropy::<2>::new(p, k, 0.0).with_chebyshev(use_chebyshev);
    let est_q = KozachenkoLeonenkoEntropy::<2>::new(q, k, 0.0).with_chebyshev(use_chebyshev);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[rstest]
#[case(2, 2.2308114816247993)]
#[case(4, 2.2419327972250715)]
#[case(6, 2.311756080564772)]
fn kl_cross_unequal_short_query_matches_python(#[case] k: usize, #[case] expected: f64) {
    let (p, q) = unequal_short_query();
    // k=6 exceeds len(P)=4 but satisfies len(P) < k <= len(Q)=8.
    let est_p = KozachenkoLeonenkoEntropy::<1>::new(p, k, 0.0).with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new(q, k, 0.0).with_chebyshev(false);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[rstest]
#[case(1, 1.438675430748474)]
#[case(3, 1.953549824034856)]
#[case(4, 1.9873730480561533)]
fn kl_cross_unequal_long_query_matches_python(#[case] k: usize, #[case] expected: f64) {
    let (p, q) = unequal_long_query();
    let est_p = KozachenkoLeonenkoEntropy::<1>::new(p, k, 0.0).with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new(q, k, 0.0).with_chebyshev(false);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[test]
fn kl_cross_constant_and_partial_duplicates_match_python() {
    let p_const = constant_input(3);
    let q_const = constant_input(3);
    let est_p = KozachenkoLeonenkoEntropy::<1>::new(p_const.clone(), 2, 0.0).with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new(q_const.clone(), 2, 0.0).with_chebyshev(false);
    // All distances are zero, so the distance sum is empty. The base constant
    // depends only on the reference size M via digamma(M).
    assert_f64(est_p.cross_entropy(&est_q), 0.5);

    // Unequal constant clouds: zero-distance sum contributes nothing, but
    // digamma(M) changes with the reference length.
    let est_q5 =
        KozachenkoLeonenkoEntropy::<1>::new(constant_input(5), 2, 0.0).with_chebyshev(false);
    assert_f64(est_p.cross_entropy(&est_q5), 1.083333333333333);
    assert_f64(est_q5.cross_entropy(&est_p), 0.5);
    let est_p_type2 = KozachenkoLeonenkoEntropy::<1>::new(p_const, 2, 0.0)
        .with_type(KsgType::Type2)
        .with_chebyshev(false);
    let est_q5_type2 = KozachenkoLeonenkoEntropy::<1>::new(constant_input(5), 2, 0.0)
        .with_type(KsgType::Type2)
        .with_chebyshev(false);
    assert_f64(est_p_type2.cross_entropy(&est_q5_type2), 1.583333333333333);
    assert_f64(est_q5_type2.cross_entropy(&est_p_type2), 1.0);

    let p_dup = array![[1.0], [1.0], [2.0], [3.0]];
    let q_dup = array![[1.0], [1.0], [2.0], [3.0], [4.0]];
    let est_p = KozachenkoLeonenkoEntropy::<1>::new(p_dup.clone(), 2, 0.0).with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new(q_dup.clone(), 2, 0.0).with_chebyshev(false);
    assert_f64(est_p.cross_entropy(&est_q), 1.4299069236133057);
    assert_f64(est_q.cross_entropy(&est_p), 1.3878510777812894);

    let est_p = KozachenkoLeonenkoEntropy::<1>::new(p_dup, 2, 0.0)
        .with_type(KsgType::Type2)
        .with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new(q_dup, 2, 0.0)
        .with_type(KsgType::Type2)
        .with_chebyshev(false);
    assert_f64(est_p.cross_entropy(&est_q), 1.9299069236133057);
    assert_f64(est_q.cross_entropy(&est_p), 1.8878510777812894);
}

#[test]
fn kl_cross_ksg_types_unequal_both_directions_match_python() {
    let (p_short, q_long) = unequal_short_query();
    let (p_long, q_short) = unequal_long_query();

    for ksg_type in [KsgType::Type1, KsgType::Type2] {
        let est_p_short = KozachenkoLeonenkoEntropy::<1>::new(p_short.clone(), 2, 0.0)
            .with_type(ksg_type)
            .with_chebyshev(false);
        let est_q_long = KozachenkoLeonenkoEntropy::<1>::new(q_long.clone(), 2, 0.0)
            .with_type(ksg_type)
            .with_chebyshev(false);
        let short_expected = if ksg_type == KsgType::Type1 {
            2.2308114816247993
        } else {
            2.7308114816247993
        };
        assert_f64(est_p_short.cross_entropy(&est_q_long), short_expected);

        let est_p_long = KozachenkoLeonenkoEntropy::<1>::new(p_long.clone(), 2, 0.0)
            .with_type(ksg_type)
            .with_chebyshev(false);
        let est_q_short = KozachenkoLeonenkoEntropy::<1>::new(q_short.clone(), 2, 0.0)
            .with_type(ksg_type)
            .with_chebyshev(false);
        let long_expected = if ksg_type == KsgType::Type1 {
            2.119730112541045
        } else {
            2.619730112541045
        };
        assert_f64(est_p_long.cross_entropy(&est_q_short), long_expected);
    }
}

#[test]
fn kl_cross_chebyshev_partial_duplicates_match_python() {
    let p: Array2<f64> = array![[1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    let q: Array2<f64> = array![[1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]];
    let est_p = KozachenkoLeonenkoEntropy::<2>::new(p.clone(), 2, 0.0).with_chebyshev(true);
    let est_q = KozachenkoLeonenkoEntropy::<2>::new(q.clone(), 2, 0.0).with_chebyshev(true);
    assert_f64(est_p.cross_entropy(&est_q), 1.7764805138932784);

    let est_q_rev = KozachenkoLeonenkoEntropy::<2>::new(q, 2, 0.0).with_chebyshev(true);
    let est_p_rev = KozachenkoLeonenkoEntropy::<2>::new(p, 2, 0.0).with_chebyshev(true);
    assert_f64(est_q_rev.cross_entropy(&est_p_rev), 1.9423688222292457);
}

#[test]
fn kl_empty_and_small_n_match_python() {
    let empty = Array2::<f64>::zeros((0, 1));
    let est = KozachenkoLeonenkoEntropy::<1>::new(empty.clone(), 1, 0.0).with_chebyshev(false);
    assert!(est.global_value().is_nan());
    assert!(est.local_values().is_empty());

    // N=1: missing neighbors give infinite distances in SciPy's KDTree.
    let one = array![[5.0]];
    for k in [1, 2] {
        let est = KozachenkoLeonenkoEntropy::<1>::new(one.clone(), k, 0.0).with_chebyshev(false);
        assert!(est.global_value().is_infinite() && est.global_value().is_sign_positive());
        assert_local(&est.local_values(), &[f64::INFINITY]);
    }

    // k >= N for self queries gives all-infinite distances/local values/global.
    for (n, k) in [(2usize, 2usize), (3, 4), (5, 5)] {
        let data: Array2<f64> = Array1::from_iter((0..n).map(|i| i as f64))
            .into_shape_with_order((n, 1))
            .unwrap();
        let est = KozachenkoLeonenkoEntropy::<1>::new(data, k, 0.0).with_chebyshev(false);
        assert!(est.global_value().is_infinite() && est.global_value().is_sign_positive());
        assert_local(&est.local_values(), &vec![f64::INFINITY; n]);
    }
}

#[test]
fn kl_cross_empty_clouds_match_python() {
    let empty = Array2::<f64>::zeros((0, 1));
    let q3 = array![[0.0], [1.0], [2.0]];

    // Empty query P gives NaN even with non-empty Q and even when k > len(Q)
    // (the NaN check runs before the k-bound check).
    let est_empty =
        KozachenkoLeonenkoEntropy::<1>::new(empty.clone(), 4, 0.0).with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new(q3.clone(), 4, 0.0).with_chebyshev(false);
    assert!(est_empty.cross_entropy(&est_q).is_nan());

    // Empty reference Q gives NaN regardless of P (including k <= len(P)).
    let est_p = KozachenkoLeonenkoEntropy::<1>::new(q3, 1, 0.0).with_chebyshev(false);
    let est_q_empty =
        KozachenkoLeonenkoEntropy::<1>::new(empty.clone(), 1, 0.0).with_chebyshev(false);
    assert!(est_p.cross_entropy(&est_q_empty).is_nan());
    let est_p_empty =
        KozachenkoLeonenkoEntropy::<1>::new(empty.clone(), 1, 0.0).with_chebyshev(false);
    assert!(est_p_empty.cross_entropy(&est_q_empty).is_nan());

    // Both empty also NaN.
    let est_p_empty_k1 =
        KozachenkoLeonenkoEntropy::<1>::new(empty.clone(), 1, 0.0).with_chebyshev(false);
    let est_q_empty_k1 = KozachenkoLeonenkoEntropy::<1>::new(empty, 1, 0.0).with_chebyshev(false);
    assert!(est_p_empty_k1.cross_entropy(&est_q_empty_k1).is_nan());
}

#[test]
fn kl_cross_k_greater_than_reference_gives_inf_like_python() {
    let p = array![[0.0], [1.0], [2.0], [3.0]];
    let q = array![[0.0], [1.0], [2.0]];
    let est_p = KozachenkoLeonenkoEntropy::<1>::new(p, 4, 0.0).with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new(q, 4, 0.0).with_chebyshev(false);
    assert!(est_p.cross_entropy(&est_q).is_infinite());
    assert!(est_p.cross_entropy(&est_q).is_sign_positive());
}

#[rstest]
#[case(2.0, 4.7950883187695)]
#[case(10.0, 1.4434654158075897)]
fn kl_global_base_scaling_matches_python(#[case] base: f64, #[case] expected: f64) {
    let data: Array2<f64> = array![[0.0], [1.0], [3.0], [6.0], [10.0], [15.0]];
    let est = KozachenkoLeonenkoEntropy::<1>::new(data, 2, 0.0)
        .with_chebyshev(false)
        .with_base(base);
    assert_f64(est.global_value(), expected);
    assert_f64(est.local_values().mean().unwrap(), expected);
}

#[rstest]
#[case(2.0, 3.335159033175704)]
#[case(10.0, 1.0039829092955697)]
fn kl_cross_base_scaling_matches_python(#[case] base: f64, #[case] expected: f64) {
    let (p, q) = unequal_short_query();
    let est_p = KozachenkoLeonenkoEntropy::<1>::new(p, 6, 0.0)
        .with_chebyshev(false)
        .with_base(base);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new(q, 6, 0.0)
        .with_chebyshev(false)
        .with_base(base);
    assert_f64(est_p.cross_entropy(&est_q), expected);
}

#[test]
#[should_panic(expected = "data must be finite")]
fn kl_new_rejects_nan_input() {
    let _ = KozachenkoLeonenkoEntropy::<1>::new(array![[0.0], [f64::NAN]], 1, 0.0);
}

#[test]
#[should_panic(expected = "data must be finite")]
fn kl_new_rejects_infinite_input() {
    let _ = KozachenkoLeonenkoEntropy::<1>::new(array![[0.0], [f64::INFINITY]], 1, 0.0);
}

#[test]
#[should_panic(expected = "k must be >= 1")]
fn kl_new_rejects_zero_k() {
    let _ = KozachenkoLeonenkoEntropy::<1>::new(duplicate_input(), 0, 0.0);
}
