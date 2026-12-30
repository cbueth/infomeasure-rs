// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use approx::assert_abs_diff_eq;
use ndarray::Array1;

use infomeasure::estimators::approaches::ordinal::ordinal_estimator::OrdinalEntropy;
use infomeasure::estimators::{CrossEntropy, JointEntropy};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rstest::*;
use validation::python;

#[rstest]
#[case(vec![1.0, 2.0, 3.0, 2.0, 1.0], vec![0.0, 1.0, 0.0, 1.0, 0.0])]
#[case(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![5.0, 4.0, 3.0, 2.0, 1.0])] // disjoint
#[case(vec![0.0, 0.0, 1.0, 1.0, 2.0], vec![2.0, 2.0, 1.0, 1.0, 0.0])]
#[case({
    let mut rng = StdRng::seed_from_u64(265473);
    (0..100).map(|_| rng.gen_range(0.0..10.0)).collect()
}, {
    let mut rng = StdRng::seed_from_u64(123);
    (0..100).map(|_| rng.gen_range(0.0..10.0)).collect()
})]
fn ordinal_joint_entropy_python_parity_basic(#[case] x_vec: Vec<f64>, #[case] y_vec: Vec<f64>) {
    // Two small series with simple patterns
    let x = Array1::from(x_vec);
    let y = Array1::from(y_vec);
    let order = 3usize;
    let step = 1usize;

    // Rust joint entropy
    let h_rust = <OrdinalEntropy as JointEntropy>::joint_entropy(
        &[x.clone(), y.clone()],
        (order, step, true),
    );

    // Python joint entropy: reduce both to symbols then reduce_joint_space and compute discrete entropy
    let kwargs = vec![
        ("embedding_dim".to_string(), order.to_string()),
        ("stable".to_string(), "True".to_string()),
    ];

    // symbolize both using Python then compute discrete entropy of joint
    let h_py = python::calculate_ordinal_joint_entropy_two_float(
        x.as_slice().unwrap(),
        y.as_slice().unwrap(),
        &kwargs,
    )
    .expect("python joint ordinal failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-10);
    println!("Ordinal joint entropy (Rust vs Python): {h_rust:.10} vs {h_py:.10}");
}
#[test]
fn ordinal_cross_entropy_python_parity_overlap_and_disjoint() {
    // Overlapping supports
    let x = Array1::from(vec![1.0, 2.0, 3.0, 2.0, 1.0]);
    let y = Array1::from(vec![2.0, 3.0, 2.0, 1.0, 0.0]);
    let order = 2usize;
    let step = 1usize;

    let ex = OrdinalEntropy::new_with_step_and_stable(x.clone(), order, step, true);
    let ey = OrdinalEntropy::new_with_step_and_stable(y.clone(), order, step, true);
    let hcx_rust = ex.cross_entropy(&ey);
    let kwargs = vec![
        ("embedding_dim".to_string(), order.to_string()),
        ("stable".to_string(), "True".to_string()),
    ];
    let hcx_py = python::calculate_ordinal_cross_entropy_two_float(
        x.as_slice().unwrap(),
        y.as_slice().unwrap(),
        &kwargs,
    )
    .expect("python cross ordinal failed");
    assert_abs_diff_eq!(hcx_rust, hcx_py, epsilon = 1e-10);
    println!("Ordinal cross entropy (Rust vs Python): {hcx_rust:.10} vs {hcx_py:.10}");

    // Disjoint supports: craft sequences to create different single patterns
    // For order=3, monotonic increasing vs monotonic decreasing produce disjoint pattern sets of length 1 each.
    let a = Array1::from(vec![0.0, 1.0, 2.0, 3.0]); // strictly increasing -> only [0,1,2]
    let b = Array1::from(vec![3.0, 2.0, 1.0, 0.0]); // strictly decreasing -> only [2,1,0]
    let ea = OrdinalEntropy::new_with_step_and_stable(a.clone(), 3, 1, true);
    let eb = OrdinalEntropy::new_with_step_and_stable(b.clone(), 3, 1, true);
    let hcx_rust_disjoint = ea.cross_entropy(&eb);
    let hcx_py_disjoint = python::calculate_ordinal_cross_entropy_two_float(
        a.as_slice().unwrap(),
        b.as_slice().unwrap(),
        &[
            ("embedding_dim".to_string(), 3.to_string()),
            ("stable".to_string(), "True".to_string()),
        ],
    )
    .expect("python cross ordinal failed (disjoint)");
    assert_abs_diff_eq!(hcx_rust_disjoint, hcx_py_disjoint, epsilon = 1e-12);
    println!(
        "Ordinal cross entropy (Rust vs Python, disjoint): {hcx_rust_disjoint:.10} vs {hcx_py_disjoint:.10}"
    );
}

#[test]
fn ordinal_cross_entropy_order_two_ties_match_python() {
    let x = Array1::from(vec![1.0, 1.0, 2.0]);
    let y = Array1::from(vec![2.0, 1.0, 1.0]);
    let ex = OrdinalEntropy::new_with_step_and_stable(x.clone(), 2, 1, true);
    let ey = OrdinalEntropy::new_with_step_and_stable(y.clone(), 2, 1, true);
    let h_rust = ex.cross_entropy(&ey);
    assert_abs_diff_eq!(h_rust, 2.0_f64.ln(), epsilon = 1e-12);

    let kwargs = [
        ("embedding_dim".to_string(), 2.to_string()),
        ("stable".to_string(), "True".to_string()),
    ];
    let h_py = python::calculate_ordinal_cross_entropy_two_float(
        x.as_slice().unwrap(),
        y.as_slice().unwrap(),
        &kwargs,
    )
    .expect("python cross ordinal ties");
    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-10);
}

#[test]
fn ordinal_cross_entropy_high_order_disjoint_supports_are_zero() {
    let mut x_values: Vec<f64> = (1..=13).map(|value| value as f64).collect();
    x_values.push(0.0);
    let mut y_values: Vec<f64> = (1..=13).rev().map(|value| value as f64).collect();
    y_values.push(14.0);

    let ex = OrdinalEntropy::new_with_step_and_stable(Array1::from(x_values), 13, 1, true);
    let ey = OrdinalEntropy::new_with_step_and_stable(Array1::from(y_values), 13, 1, true);
    assert_abs_diff_eq!(ex.cross_entropy(&ey), 0.0, epsilon = 1e-12);
}

#[test]
fn ordinal_cross_entropy_high_order_matches_python() {
    let x_values: Vec<f64> = (0..18).map(|i| ((i * 7) % 19) as f64).collect();
    let y_values = x_values[3..].to_vec();
    let ex = OrdinalEntropy::new_with_step_and_stable(Array1::from(x_values.clone()), 13, 1, true);
    let ey = OrdinalEntropy::new_with_step_and_stable(Array1::from(y_values.clone()), 13, 1, true);
    let h_rust = ex.cross_entropy(&ey);
    assert_abs_diff_eq!(h_rust, 0.5 * 3.0_f64.ln(), epsilon = 1e-12);

    let kwargs = [
        ("embedding_dim".to_string(), 13.to_string()),
        ("stable".to_string(), "True".to_string()),
    ];
    let h_py = python::calculate_ordinal_cross_entropy_two_float(&x_values, &y_values, &kwargs)
        .expect("python cross ordinal high order");
    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-10);
}
