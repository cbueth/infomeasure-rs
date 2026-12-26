// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use approx::assert_abs_diff_eq;
use infomeasure::estimators::approaches::expfam::kozachenko_leonenko::KozachenkoLeonenkoEntropy;
use infomeasure::estimators::{CrossEntropy, GlobalValue, JointEntropy, KsgType};
use ndarray::{Array1, Array2, array};
use rstest::rstest;
use validation::python;

fn flat_from_array2(a: &Array2<f64>) -> Vec<f64> {
    let mut v = Vec::with_capacity(a.len());
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            v.push(a[(r, c)]);
        }
    }
    v
}

#[rstest]
#[case(3)]
#[case(5)]
fn kl_joint_python_parity_2d(#[case] k: usize) {
    let x = Array1::from(vec![0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0]);
    let y = Array1::from(vec![0.1, 1.2, 2.9, 6.1, 9.8, 15.2, 21.1, 27.9]);

    let series = [x.clone(), y.clone()];

    // Rust Joint Entropy (defaults to Chebyshev/max norm)
    let h_rust = KozachenkoLeonenkoEntropy::<2>::joint_entropy(&series, (k, 0.0));

    // Python Joint Entropy (use minkowski_p=inf to match Rust's Chebyshev default)
    let mut joined = Array2::zeros((x.len(), 2));
    for i in 0..x.len() {
        joined[[i, 0]] = x[i];
        joined[[i, 1]] = y[i];
    }
    let flat = flat_from_array2(&joined);
    let kwargs = vec![
        ("k".to_string(), format!("{k}")),
        ("minkowski_p".to_string(), "inf".to_string()),
        ("noise_level".to_string(), "0".to_string()),
    ];
    let h_py =
        python::calculate_entropy_float_nd(&flat, 2, "kl", &kwargs).expect("python kl failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}

#[rstest]
#[case(3)]
#[case(4)]
fn kl_cross_python_parity_1d(#[case] k: usize) {
    let p_data = Array1::from(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let q_data = Array1::from(vec![0.1, 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1]);

    let est_p = KozachenkoLeonenkoEntropy::<1>::new_1d(p_data.clone(), k, 0.0);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new_1d(q_data.clone(), k, 0.0);

    let h_rust = est_p.cross_entropy(&est_q);

    let kwargs = vec![
        ("k".to_string(), format!("{k}")),
        ("minkowski_p".to_string(), "2".to_string()),
        ("noise_level".to_string(), "0".to_string()),
    ];
    let h_py = python::calculate_cross_entropy_float_nd(
        p_data.as_slice().unwrap(),
        q_data.as_slice().unwrap(),
        1,
        "kl",
        &kwargs,
    )
    .expect("python cross kl failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}

#[rstest]
#[case(3)]
#[case(5)]
fn kl_cross_python_parity_2d(#[case] k: usize) {
    let p_data: Array2<f64> = array![
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [3.0, 3.0],
        [4.0, 4.0],
        [5.0, 5.0],
        [6.0, 6.0],
        [7.0, 7.0]
    ];
    let q_data: Array2<f64> = array![
        [0.1, 0.1],
        [1.1, 1.1],
        [2.1, 2.1],
        [3.1, 3.1],
        [4.1, 4.1],
        [5.1, 5.1],
        [6.1, 6.1],
        [7.1, 7.1]
    ];

    let est_p = KozachenkoLeonenkoEntropy::<2>::new(p_data.clone(), k, 0.0).with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<2>::new(q_data.clone(), k, 0.0).with_chebyshev(false);

    let h_rust = est_p.cross_entropy(&est_q);

    let flat_p = flat_from_array2(&p_data);
    let flat_q = flat_from_array2(&q_data);

    let kwargs = vec![
        ("k".to_string(), format!("{k}")),
        ("minkowski_p".to_string(), "2".to_string()),
        ("noise_level".to_string(), "0".to_string()),
    ];
    let h_py = python::calculate_cross_entropy_float_nd(&flat_p, &flat_q, 2, "kl", &kwargs)
        .expect("python cross kl failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}

// The cross-entropy cases below use hardcoded expectations from the updated
// query-size-N normalization. Published infomeasure 0.6.4 still uses the M
// denominator for cross-entropy, so these cases intentionally avoid live
// Python comparison.

#[rstest]
#[case(false, 2.311756080564772)]
#[case(true, 2.311756080564772)]
fn kl_cross_short_query_long_reference_matches_formula(
    #[case] use_cheb: bool,
    #[case] expected: f64,
) {
    // len(P)=4 < k=6 <= len(Q)=8 is valid for cross-entropy.
    let p_data = Array1::from(vec![0.0, 1.0, 2.0, 3.0]);
    let q_data = Array1::from(vec![0.1, 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1]);
    let est_p = KozachenkoLeonenkoEntropy::<1>::new_1d(p_data, 6, 0.0).with_chebyshev(use_cheb);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new_1d(q_data, 6, 0.0).with_chebyshev(use_cheb);
    assert_abs_diff_eq!(est_p.cross_entropy(&est_q), expected, epsilon = 1e-10);
}

#[rstest]
#[case(1, 1.438675430748474)]
#[case(3, 1.953549824034856)]
#[case(4, 1.9873730480561533)]
fn kl_cross_long_query_short_reference_matches_formula(#[case] k: usize, #[case] expected: f64) {
    let p_data = Array1::from(vec![0.2, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2]);
    let q_data = Array1::from(vec![0.15, 1.15, 2.15, 3.15]);
    let est_p = KozachenkoLeonenkoEntropy::<1>::new_1d(p_data, k, 0.0).with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new_1d(q_data, k, 0.0).with_chebyshev(false);
    assert_abs_diff_eq!(est_p.cross_entropy(&est_q), expected, epsilon = 1e-10);
}

#[test]
fn kl_cross_duplicates_and_constant_matches_formula() {
    let p_dup = array![[1.0], [1.0], [2.0], [3.0]];
    let q_dup = array![[1.0], [1.0], [2.0], [3.0], [4.0]];
    for (use_cheb, expected_pq, expected_qp) in [
        (false, 1.4299069236133057, 1.3878510777812894),
        (true, 1.4299069236133057, 1.3878510777812894),
    ] {
        let est_p =
            KozachenkoLeonenkoEntropy::<1>::new(p_dup.clone(), 2, 0.0).with_chebyshev(use_cheb);
        let est_q =
            KozachenkoLeonenkoEntropy::<1>::new(q_dup.clone(), 2, 0.0).with_chebyshev(use_cheb);
        assert_abs_diff_eq!(est_p.cross_entropy(&est_q), expected_pq, epsilon = 1e-10);
        assert_abs_diff_eq!(est_q.cross_entropy(&est_p), expected_qp, epsilon = 1e-10);
    }

    let c3 = Array2::from_elem((3, 1), 1.0);
    let c5 = Array2::from_elem((5, 1), 1.0);
    let est_c3 = KozachenkoLeonenkoEntropy::<1>::new(c3, 2, 0.0).with_chebyshev(false);
    let est_c5 = KozachenkoLeonenkoEntropy::<1>::new(c5, 2, 0.0).with_chebyshev(false);
    assert_abs_diff_eq!(est_c3.cross_entropy(&est_c3), 0.5, epsilon = 1e-12);
    assert_abs_diff_eq!(
        est_c3.cross_entropy(&est_c5),
        1.083333333333333,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(est_c5.cross_entropy(&est_c3), 0.5, epsilon = 1e-12);
}

#[test]
fn kl_cross_empty_clouds_matches_formula() {
    let empty: Array2<f64> = Array2::zeros((0, 1));
    let q = array![[0.0], [1.0], [2.0]];
    for k in [1, 4] {
        let est_p_empty =
            KozachenkoLeonenkoEntropy::<1>::new(empty.clone(), k, 0.0).with_chebyshev(false);
        let est_q = KozachenkoLeonenkoEntropy::<1>::new(q.clone(), k, 0.0).with_chebyshev(false);
        let est_p = KozachenkoLeonenkoEntropy::<1>::new(q.clone(), k, 0.0).with_chebyshev(false);
        let est_q_empty =
            KozachenkoLeonenkoEntropy::<1>::new(empty.clone(), k, 0.0).with_chebyshev(false);
        assert!(est_p_empty.cross_entropy(&est_q).is_nan());
        assert!(est_p.cross_entropy(&est_q_empty).is_nan());
        assert!(est_p_empty.cross_entropy(&est_q_empty).is_nan());
    }
}

#[rstest]
#[case(0, KsgType::Type1, 2.2308114816247993)]
#[case(0, KsgType::Type2, 2.7308114816247993)]
#[case(1, KsgType::Type1, 2.119730112541045)]
#[case(1, KsgType::Type2, 2.619730112541045)]
fn kl_cross_unequal_ksg_types_matches_formula(
    #[case] direction: usize,
    #[case] ksg_type: KsgType,
    #[case] expected: f64,
) {
    let p_short = Array1::from(vec![0.0, 1.0, 2.0, 3.0]);
    let q_long = Array1::from(vec![0.1, 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1]);
    let p_long = Array1::from(vec![0.2, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2]);
    let q_short = Array1::from(vec![0.15, 1.15, 2.15, 3.15]);
    let (p_data, q_data) = if direction == 0 {
        (p_short, q_long)
    } else {
        (p_long, q_short)
    };

    let est_p = KozachenkoLeonenkoEntropy::<1>::new_1d(p_data, 2, 0.0)
        .with_type(ksg_type)
        .with_chebyshev(false);
    let est_q = KozachenkoLeonenkoEntropy::<1>::new_1d(q_data, 2, 0.0)
        .with_type(ksg_type)
        .with_chebyshev(false);

    assert_abs_diff_eq!(est_p.cross_entropy(&est_q), expected, epsilon = 1e-10);
}

#[test]
fn kl_small_n_python_parity() {
    let data = array![[5.0]];
    let est = KozachenkoLeonenkoEntropy::<1>::new(data.clone(), 1, 0.0).with_chebyshev(false);
    assert!(est.global_value().is_infinite());
    let flat = flat_from_array2(&data);
    let kwargs = vec![
        ("k".to_string(), "1".to_string()),
        ("minkowski_p".to_string(), "2".to_string()),
        ("noise_level".to_string(), "0".to_string()),
    ];
    let h_py =
        python::calculate_entropy_float_nd(&flat, 1, "kl", &kwargs).expect("python KL global");
    assert!(h_py.is_infinite());
}
