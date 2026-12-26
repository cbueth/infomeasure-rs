// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::disallowed_names, clippy::unnecessary_to_owned)]

use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2};
use validation::python;

use infomeasure::estimators::approaches::expfam::renyi::RenyiEntropy;
use infomeasure::estimators::{CrossEntropy, GlobalValue, JointEntropy, OptionalLocalValues};
use rstest::rstest;

fn python_renyi_entropy(data: &Array2<f64>, k: usize, alpha: f64) -> f64 {
    // Serialize data as JSON 2D array
    let rows = data.nrows();
    let mut vec2d: Vec<Vec<f64>> = Vec::with_capacity(rows);
    for i in 0..rows {
        vec2d.push(data.row(i).to_vec());
    }

    {
        let mut flat: Vec<f64> = Vec::with_capacity(data.len());
        for r in 0..data.nrows() {
            for c in 0..data.ncols() {
                flat.push(data[(r, c)]);
            }
        }
        let dims = data.ncols();
        let kwargs = vec![
            ("k".to_string(), k.to_string()),
            ("alpha".to_string(), alpha.to_string()),
        ];
        python::calculate_entropy_float_nd(&flat, dims, "renyi", &kwargs)
            .expect("python renyi failed")
    }
}

#[test]
fn renyi_python_parity_1d() {
    // Simple 1D dataset
    let x = Array1::from(vec![0.0, 1.0, 3.0, 6.0, 10.0, 15.0]);
    let data = x.into_shape_with_order((6, 1)).unwrap();

    for &(k, alpha) in &[(1usize, 0.5f64), (2, 0.5), (1, 2.0), (3, 2.0)] {
        let est = RenyiEntropy::<1>::new(data.clone(), k, alpha, 0.0);
        let h_rust = est.global_value();
        let h_py = python_renyi_entropy(&data, k, alpha);
        assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-10);
        // local values are not provided
        assert!(est.local_values_opt().is_err());
    }
}

#[test]
fn renyi_python_parity_2d() {
    // Simple 2D dataset
    let data = Array2::from_shape_vec(
        (5, 2),
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0],
    )
    .unwrap();

    for &(k, alpha) in &[(1usize, 0.5f64), (2, 0.5), (1, 2.0)] {
        let est = RenyiEntropy::<2>::new(data.clone(), k, alpha, 0.0);
        let h_rust = est.global_value();
        let h_py = python_renyi_entropy(&data, k, alpha);
        assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-10);
    }
}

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
#[case(3, 0.5)]
#[case(5, 2.0)]
fn renyi_joint_python_parity_2d(#[case] k: usize, #[case] alpha: f64) {
    let x = Array1::from(vec![0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0]);
    let y = Array1::from(vec![0.1, 1.2, 2.9, 6.1, 9.8, 15.2, 21.1, 27.9]);

    let series = [x.clone(), y.clone()];

    // Rust Joint Entropy
    let h_rust = RenyiEntropy::<2>::joint_entropy(&series, (k, alpha, 0.0));

    // Python Joint Entropy
    let mut joined = Array2::zeros((x.len(), 2));
    for i in 0..x.len() {
        joined[[i, 0]] = x[i];
        joined[[i, 1]] = y[i];
    }
    let flat = flat_from_array2(&joined);
    let kwargs = vec![
        ("k".to_string(), format!("{k}")),
        ("alpha".to_string(), format!("{alpha}")),
    ];
    let h_py = python::calculate_entropy_float_nd(&flat, 2, "renyi", &kwargs)
        .expect("python renyi failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}

#[rstest]
#[case(3, 0.5)]
#[case(4, 2.0)]
fn renyi_cross_python_parity_1d(#[case] k: usize, #[case] alpha: f64) {
    let p_data = Array1::from(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let q_data = Array1::from(vec![0.1, 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1]);

    let est_p = RenyiEntropy::<1>::new_1d(p_data.clone(), k, alpha, 0.0);
    let est_q = RenyiEntropy::<1>::new_1d(q_data.clone(), k, alpha, 0.0);

    let h_rust = est_p.cross_entropy(&est_q);

    let kwargs = vec![
        ("k".to_string(), format!("{k}")),
        ("alpha".to_string(), format!("{alpha}")),
    ];
    let h_py = python::calculate_cross_entropy_float_nd(
        p_data.as_slice().unwrap(),
        q_data.as_slice().unwrap(),
        1,
        "renyi",
        &kwargs,
    )
    .expect("python cross renyi failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}

#[rstest]
#[case(3, 0.5)]
#[case(5, 2.0)]
fn renyi_cross_python_parity_2d(#[case] k: usize, #[case] alpha: f64) {
    let p_data: Array2<f64> = ndarray::array![
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [3.0, 3.0],
        [4.0, 4.0],
        [5.0, 5.0],
        [6.0, 6.0],
        [7.0, 7.0]
    ];
    let q_data: Array2<f64> = ndarray::array![
        [0.1, 0.1],
        [1.1, 1.1],
        [2.1, 2.1],
        [3.1, 3.1],
        [4.1, 4.1],
        [5.1, 5.1],
        [6.1, 6.1],
        [7.1, 7.1]
    ];

    let est_p = RenyiEntropy::<2>::new(p_data.clone(), k, alpha, 0.0);
    let est_q = RenyiEntropy::<2>::new(q_data.clone(), k, alpha, 0.0);

    let h_rust = est_p.cross_entropy(&est_q);

    let flat_p = flat_from_array2(&p_data);
    let flat_q = flat_from_array2(&q_data);

    let kwargs = vec![
        ("k".to_string(), format!("{k}")),
        ("alpha".to_string(), format!("{alpha}")),
    ];
    let h_py = python::calculate_cross_entropy_float_nd(&flat_p, &flat_q, 2, "renyi", &kwargs)
        .expect("python cross renyi failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}

#[rstest]
#[case(2, 1.0)]
#[case(6, 1.0)]
#[case(6, 0.5)]
#[case(6, 2.0)]
fn renyi_cross_python_parity_unequal_short_query(#[case] k: usize, #[case] alpha: f64) {
    // len(P)=4 < k=6 <= len(Q)=8 is valid for cross-entropy.
    let p_data = Array1::from(vec![0.0, 1.0, 2.0, 3.0]);
    let q_data = Array1::from(vec![0.1, 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1]);

    let est_p = RenyiEntropy::<1>::new_1d(p_data.clone(), k, alpha, 0.0);
    let est_q = RenyiEntropy::<1>::new_1d(q_data.clone(), k, alpha, 0.0);
    let h_rust = est_p.cross_entropy(&est_q);

    let kwargs = vec![
        ("k".to_string(), format!("{k}")),
        ("alpha".to_string(), format!("{alpha}")),
    ];
    let h_py = python::calculate_cross_entropy_float_nd(
        p_data.as_slice().unwrap(),
        q_data.as_slice().unwrap(),
        1,
        "renyi",
        &kwargs,
    )
    .expect("python cross renyi failed");
    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-10);
}

// Live k=1 unequal-long-query parity is omitted because released Python
// versions may fail on 1D KDTree results. The hardcoded k=1 coverage lives in
// renyi_tsallis_core_parity.rs.
#[rstest]
#[case(3, 1.0)]
#[case(4, 0.5)]
fn renyi_cross_python_parity_unequal_long_query(#[case] k: usize, #[case] alpha: f64) {
    let p_data = Array1::from(vec![0.2, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2]);
    let q_data = Array1::from(vec![0.15, 1.15, 2.15, 3.15]);

    let est_p = RenyiEntropy::<1>::new_1d(p_data.clone(), k, alpha, 0.0);
    let est_q = RenyiEntropy::<1>::new_1d(q_data.clone(), k, alpha, 0.0);
    let h_rust = est_p.cross_entropy(&est_q);

    let kwargs = vec![
        ("k".to_string(), format!("{k}")),
        ("alpha".to_string(), format!("{alpha}")),
    ];
    let h_py = python::calculate_cross_entropy_float_nd(
        p_data.as_slice().unwrap(),
        q_data.as_slice().unwrap(),
        1,
        "renyi",
        &kwargs,
    )
    .expect("python cross renyi failed");
    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-10);
}

#[rstest]
#[case(3, 1.0, 1.156657206581369)]
#[case(2, 1.0, 0.6626628826325475)]
#[case(2, 2.0, 2.995732273553991)]
fn renyi_duplicate_radii_python_parity(
    #[case] k: usize,
    #[case] alpha: f64,
    #[case] expected: f64,
) {
    let dup = Array1::from(vec![1.0, 1.0, 1.0, 2.0, 2.0])
        .into_shape_with_order((5, 1))
        .unwrap();
    let est = RenyiEntropy::<1>::new(dup.clone(), k, alpha, 0.0);
    let h_rust = est.global_value();
    let h_py = python_renyi_entropy(&dup, k, alpha);
    assert_abs_diff_eq!(h_rust, expected, epsilon = 1e-10);
    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-10);
}

#[test]
fn renyi_constant_shannon_python_parity() {
    let data = Array1::from(vec![1.0, 1.0, 1.0, 1.0, 1.0])
        .into_shape_with_order((5, 1))
        .unwrap();
    let est = RenyiEntropy::<1>::new(data.clone(), 2, 1.0, 0.0);
    let h_rust = est.global_value();
    let h_py = python_renyi_entropy(&data, 2, 1.0);
    assert_abs_diff_eq!(h_rust, 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-10);
}

#[rstest]
#[case(3.0, 0.0)]
#[case(3.0 - 1e-13, 18.431975126198985)]
fn renyi_exact_branch_near_boundary_python_parity(#[case] alpha: f64, #[case] expected: f64) {
    let data = Array1::from(vec![0.0, 1.0, 3.0, 6.0, 10.0, 15.0])
        .into_shape_with_order((6, 1))
        .unwrap();
    let est = RenyiEntropy::<1>::new(data.clone(), 2, alpha, 0.0);
    let h_rust = est.global_value();
    let h_py = python_renyi_entropy(&data, 2, alpha);
    assert_abs_diff_eq!(h_rust, expected, epsilon = 1e-8);
    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}
