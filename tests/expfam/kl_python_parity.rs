// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use approx::assert_abs_diff_eq;
use infomeasure::estimators::{GlobalValue, KozachenkoLeonenkoEntropy, KsgType, LocalValues};
use ndarray::{Array2, array};
use rand::prelude::*;
use rand_distr::Normal;
use rstest::rstest;
use validation::python;

/// Helper to convert Array2 to flat Vec<f64> for Python interface
fn flat_from_array2(data: &Array2<f64>) -> Vec<f64> {
    data.as_slice().unwrap().to_vec()
}

#[derive(Debug, Clone, Copy)]
enum DataScenario {
    NoTies,
    Ties,
    Gaussian,
}

impl DataScenario {
    fn generate(&self, dim: usize) -> Array2<f64> {
        match (self, dim) {
            (DataScenario::NoTies, 1) => array![[0.0], [1.0], [3.0], [6.0], [10.0], [15.0]],
            (DataScenario::NoTies, 2) => array![
                [0.0, 0.0],
                [1.1, 0.1],
                [2.3, 0.4],
                [3.6, 0.9],
                [5.0, 1.6],
                [6.5, 2.5],
            ],
            (DataScenario::NoTies, 3) => array![
                [0.0, 0.0, 0.0],
                [1.1, 0.1, 0.01],
                [2.3, 0.4, 0.08],
                [3.6, 0.9, 0.27],
                [5.0, 1.6, 0.64],
                [6.5, 2.5, 1.25],
            ],
            (DataScenario::Ties, 1) => array![[0.0], [1.0], [1.0], [2.0], [2.0], [3.0]],
            (DataScenario::Ties, 2) => array![
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.0],
                [0.0, -1.0],
                [1.0, 1.0],
            ],
            (DataScenario::Ties, 3) => array![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            (DataScenario::Gaussian, d) => {
                let mut rng = StdRng::seed_from_u64(857);
                let normal = Normal::new(0.0, 1.0).unwrap();
                let n_samples = 200;
                let mut data = Array2::zeros((n_samples, d));
                for i in 0..n_samples {
                    for j in 0..d {
                        data[[i, j]] = normal.sample(&mut rng);
                    }
                }
                data
            }
            _ => panic!("Unsupported dimension {} for scenario {:?}", dim, self),
        }
    }
}

// 1D - use rstest parameterized testing
#[rstest]
fn kl_python_parity_1d(
    #[values(DataScenario::NoTies, DataScenario::Ties, DataScenario::Gaussian)]
    scenario: DataScenario,
    #[values(KsgType::Type1, KsgType::Type2)] ksg_type: KsgType,
    #[values(false, true)] use_cheb: bool,
    #[values(1, 2, 3, 4)] k: usize,
) {
    let type_id = if ksg_type == KsgType::Type1 { "1" } else { "2" };
    let p_val = if use_cheb { "np.inf" } else { "2" };

    let data = scenario.generate(1);

    // Check if k is valid for the dataset size
    if k >= data.nrows() {
        return;
    }

    let est = KozachenkoLeonenkoEntropy::<1>::new(data.clone(), k, 0.0)
        .with_type(ksg_type)
        .with_chebyshev(use_cheb);
    let h_rust = est.global_value();
    let flat = flat_from_array2(&data);
    let kwargs = vec![
        ("k".to_string(), k.to_string()),
        ("ksg_id".to_string(), type_id.to_string()),
        ("minkowski_p".to_string(), p_val.to_string()),
        ("noise_level".to_string(), "0".to_string()),
    ];
    let h_py =
        python::calculate_entropy_float_nd(&flat, 1, "kl", &kwargs).expect("python KL failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}

// 2D - use rstest parameterized testing
#[rstest]
fn kl_python_parity_2d(
    #[values(DataScenario::NoTies, DataScenario::Ties, DataScenario::Gaussian)]
    scenario: DataScenario,
    #[values(KsgType::Type1, KsgType::Type2)] ksg_type: KsgType,
    #[values(false, true)] use_cheb: bool,
    #[values(1, 2, 3, 4)] k: usize,
) {
    let type_id = if ksg_type == KsgType::Type1 { "1" } else { "2" };
    let p_val = if use_cheb { "np.inf" } else { "2" };

    let data = scenario.generate(2);

    // Check if k is valid for the dataset size
    if k >= data.nrows() {
        return;
    }

    let est = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), k, 0.0)
        .with_type(ksg_type)
        .with_chebyshev(use_cheb);
    let h_rust = est.global_value();
    let flat = flat_from_array2(&data);
    let kwargs = vec![
        ("k".to_string(), k.to_string()),
        ("ksg_id".to_string(), type_id.to_string()),
        ("minkowski_p".to_string(), p_val.to_string()),
        ("noise_level".to_string(), "0".to_string()),
    ];
    let h_py =
        python::calculate_entropy_float_nd(&flat, 2, "kl", &kwargs).expect("python KL failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}

// 3D - use rstest parameterized testing
#[rstest]
fn kl_python_parity_3d(
    #[values(DataScenario::NoTies, DataScenario::Ties, DataScenario::Gaussian)]
    scenario: DataScenario,
    #[values(KsgType::Type1, KsgType::Type2)] ksg_type: KsgType,
    #[values(false, true)] use_cheb: bool,
    #[values(1, 2, 3, 4)] k: usize,
) {
    let type_id = if ksg_type == KsgType::Type1 { "1" } else { "2" };
    let p_val = if use_cheb { "np.inf" } else { "2" };

    let data = scenario.generate(3);

    // Check if k is valid for the dataset size
    if k >= data.nrows() {
        return;
    }

    let est = KozachenkoLeonenkoEntropy::<3>::new(data.clone(), k, 0.0)
        .with_type(ksg_type)
        .with_chebyshev(use_cheb);
    let h_rust = est.global_value();
    let flat = flat_from_array2(&data);
    let kwargs = vec![
        ("k".to_string(), k.to_string()),
        ("ksg_id".to_string(), type_id.to_string()),
        ("minkowski_p".to_string(), p_val.to_string()),
        ("noise_level".to_string(), "0".to_string()),
    ];
    let h_py =
        python::calculate_entropy_float_nd(&flat, 3, "kl", &kwargs).expect("python KL failed");

    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
}

#[test]
fn kl_duplicates_and_constant_global_local_python_parity() {
    let cases: [(Array2<f64>, usize, KsgType, &str, &str); 5] = [
        (
            array![[1.0], [1.0], [1.0], [2.0], [2.0]],
            2,
            KsgType::Type1,
            "2",
            "duplicate k2 Type1 p2",
        ),
        (
            array![[1.0], [1.0], [1.0], [2.0], [2.0]],
            3,
            KsgType::Type1,
            "2",
            "duplicate k3 Type1 p2",
        ),
        (
            array![[1.0], [1.0], [1.0], [2.0], [2.0]],
            2,
            KsgType::Type2,
            "np.inf",
            "duplicate k2 Type2 p=inf",
        ),
        (
            array![[1.0], [1.0], [1.0], [1.0], [1.0]],
            2,
            KsgType::Type1,
            "2",
            "constant k2 Type1 p2",
        ),
        (
            array![[0.0], [1.0], [1.0], [2.0], [2.0], [3.0]],
            1,
            KsgType::Type2,
            "2",
            "ties k1 Type2 p2",
        ),
    ];

    for (data, k, ksg_type, p_val, label) in cases {
        let type_id = if ksg_type == KsgType::Type1 { "1" } else { "2" };
        let use_cheb = p_val == "np.inf";
        let est = KozachenkoLeonenkoEntropy::<1>::new(data.clone(), k, 0.0)
            .with_type(ksg_type)
            .with_chebyshev(use_cheb);
        let h_rust = est.global_value();
        let local_rust = est.local_values();

        let flat = flat_from_array2(&data);
        let kwargs = vec![
            ("k".to_string(), k.to_string()),
            ("ksg_id".to_string(), type_id.to_string()),
            ("minkowski_p".to_string(), p_val.to_string()),
            ("noise_level".to_string(), "0".to_string()),
        ];
        let h_py = python::calculate_entropy_float_nd(&flat, 1, "kl", &kwargs)
            .unwrap_or_else(|e| panic!("python KL global failed for {label}: {e}"));
        let local_py = python::calculate_local_entropy_float_nd(&flat, 1, "kl", &kwargs)
            .unwrap_or_else(|e| panic!("python KL local failed for {label}: {e}"));
        assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
        assert_eq!(local_rust.len(), local_py.len(), "{label}");
        for (i, (&r, &p)) in local_rust.iter().zip(local_py.iter()).enumerate() {
            assert_abs_diff_eq!(r, p, epsilon = 1e-8);
            assert!(
                (r - p).abs() <= 1e-8,
                "{label}: local[{i}] rust={r} python={p}"
            );
        }
    }
}

#[test]
fn kl_2d_duplicates_chebyshev_global_local_python_parity() {
    let data: Array2<f64> = array![[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [2.0, 2.0]];
    let est = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0).with_chebyshev(true);
    let h_rust = est.global_value();
    let local_rust = est.local_values();

    let flat = flat_from_array2(&data);
    let kwargs = vec![
        ("k".to_string(), "2".to_string()),
        ("ksg_id".to_string(), "1".to_string()),
        ("minkowski_p".to_string(), "np.inf".to_string()),
        ("noise_level".to_string(), "0".to_string()),
    ];
    let h_py =
        python::calculate_entropy_float_nd(&flat, 2, "kl", &kwargs).expect("python KL global");
    let local_py =
        python::calculate_local_entropy_float_nd(&flat, 2, "kl", &kwargs).expect("python KL local");
    assert_abs_diff_eq!(h_rust, h_py, epsilon = 1e-8);
    assert_eq!(local_rust.len(), local_py.len());
    for (&r, &p) in local_rust.iter().zip(local_py.iter()) {
        assert_abs_diff_eq!(r, p, epsilon = 1e-8);
    }
}
