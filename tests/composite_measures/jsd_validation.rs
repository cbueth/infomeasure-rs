// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Validation and error-path tests for the fallible Jensen–Shannon API.

use std::panic::{AssertUnwindSafe, catch_unwind};

use approx::assert_abs_diff_eq;
use infomeasure::estimators::approaches::discrete::mle::DiscreteEntropy;
use infomeasure::estimators::approaches::kernel::{KernelEntropy, KernelError};
use infomeasure::estimators::composite_measures::{JsdError, jsd, jsd_kernel_1d, jsd_kernel_nd};
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::GlobalValue;
use ndarray::{Array1, Array2, array};

fn discrete_pair() -> [DiscreteEntropy; 2] {
    [
        Entropy::new_discrete(array![0, 0, 1, 1, 2]),
        Entropy::new_discrete(array![0, 1, 1, 2, 2]),
    ]
}

fn discrete_triple() -> [DiscreteEntropy; 3] {
    [
        Entropy::new_discrete(array![0, 0, 1, 2, 3]),
        Entropy::new_discrete(array![0, 1, 1, 2, 3]),
        Entropy::new_discrete(array![1, 1, 2, 2, 3, 3]),
    ]
}

#[test]
fn discrete_empty_inputs_is_error() {
    let empty: [DiscreteEntropy; 0] = [];
    assert_eq!(jsd(&empty, None), Err(JsdError::EmptyInputs));
    assert_eq!(jsd(&empty, Some(&[1.0])), Err(JsdError::EmptyInputs));
}

#[test]
fn discrete_single_input_is_zero_after_weight_validation() {
    let p = Entropy::new_discrete(array![0, 0, 1, 2, 2]);
    assert_eq!(jsd(std::slice::from_ref(&p), None), Ok(0.0));
    assert_eq!(jsd(std::slice::from_ref(&p), Some(&[2.5])), Ok(0.0));

    assert_eq!(
        jsd(std::slice::from_ref(&p), Some(&[1.0, 2.0])),
        Err(JsdError::WeightsLengthMismatch {
            expected: 1,
            actual: 2,
        })
    );
    assert_eq!(
        jsd(std::slice::from_ref(&p), Some(&[0.0])),
        Err(JsdError::InvalidWeightSum { sum: 0.0 })
    );
    assert_eq!(
        jsd(std::slice::from_ref(&p), Some(&[-1.0])),
        Err(JsdError::NegativeWeight {
            index: 0,
            value: -1.0,
        })
    );
    assert!(matches!(
        jsd(std::slice::from_ref(&p), Some(&[f64::NAN])),
        Err(JsdError::NonFiniteWeight { index: 0, value }) if value.is_nan()
    ));
}

#[test]
fn discrete_weights_length_mismatch() {
    assert_eq!(
        jsd(&discrete_pair(), Some(&[0.5])),
        Err(JsdError::WeightsLengthMismatch {
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        jsd(&discrete_pair(), Some(&[0.5, 0.25, 0.25])),
        Err(JsdError::WeightsLengthMismatch {
            expected: 2,
            actual: 3,
        })
    );
    assert_eq!(
        jsd(&discrete_pair(), Some(&[])),
        Err(JsdError::WeightsLengthMismatch {
            expected: 2,
            actual: 0,
        })
    );
}

#[test]
fn discrete_weights_nonfinite_and_negative_are_reported_in_order() {
    assert!(matches!(
        jsd(&discrete_pair(), Some(&[0.5, f64::NAN])),
        Err(JsdError::NonFiniteWeight { index: 1, value }) if value.is_nan()
    ));
    assert_eq!(
        jsd(&discrete_pair(), Some(&[f64::INFINITY, 0.5])),
        Err(JsdError::NonFiniteWeight {
            index: 0,
            value: f64::INFINITY,
        })
    );
    assert_eq!(
        jsd(&discrete_pair(), Some(&[0.5, f64::NEG_INFINITY])),
        Err(JsdError::NonFiniteWeight {
            index: 1,
            value: f64::NEG_INFINITY,
        })
    );
    assert_eq!(
        jsd(&discrete_pair(), Some(&[0.5, -0.25])),
        Err(JsdError::NegativeWeight {
            index: 1,
            value: -0.25,
        })
    );
    assert_eq!(
        jsd(&discrete_pair(), Some(&[-1.0, 2.0])),
        Err(JsdError::NegativeWeight {
            index: 0,
            value: -1.0,
        })
    );
    // First invalid weight in input order wins.
    assert!(matches!(
        jsd(&discrete_pair(), Some(&[f64::NAN, -1.0])),
        Err(JsdError::NonFiniteWeight { index: 0, value }) if value.is_nan()
    ));
    assert_eq!(
        jsd(&discrete_pair(), Some(&[0.0, -1.0])),
        Err(JsdError::NegativeWeight {
            index: 1,
            value: -1.0,
        })
    );
    assert_eq!(
        jsd(&discrete_pair(), Some(&[-1.0, f64::NAN])),
        Err(JsdError::NegativeWeight {
            index: 0,
            value: -1.0,
        })
    );
    assert!(matches!(
        jsd(&discrete_triple(), Some(&[0.5, 0.25, f64::NAN])),
        Err(JsdError::NonFiniteWeight { index: 2, value }) if value.is_nan()
    ));
}

#[test]
fn discrete_weights_invalid_sum() {
    assert_eq!(
        jsd(&discrete_pair(), Some(&[0.0, 0.0])),
        Err(JsdError::InvalidWeightSum { sum: 0.0 })
    );
    assert_eq!(
        jsd(&discrete_pair(), Some(&[-0.0, -0.0])),
        Err(JsdError::InvalidWeightSum { sum: 0.0 })
    );
    assert_eq!(
        jsd(&discrete_pair(), Some(&[f64::MAX, f64::MAX])),
        Err(JsdError::InvalidWeightSum { sum: f64::INFINITY })
    );
}

#[test]
fn discrete_valid_zero_weights_and_scaling_invariance() {
    let all = discrete_triple();
    let without_first = jsd(&all[1..], None).expect("valid JSD inputs");
    let zero_weight = jsd(&all, Some(&[0.0, 2.0, 2.0])).expect("valid weighted JSD inputs");
    let negative_zero_weight =
        jsd(&all, Some(&[-0.0, 2.0, 2.0])).expect("valid weighted JSD inputs");
    assert_abs_diff_eq!(zero_weight, without_first, epsilon = 1e-12);
    assert_abs_diff_eq!(negative_zero_weight, without_first, epsilon = 1e-12);

    let scaled_a = jsd(&all, Some(&[1.0, 3.0, 0.5])).expect("valid weighted JSD inputs");
    let scaled_b = jsd(&all, Some(&[2.0, 6.0, 1.0])).expect("valid weighted JSD inputs");
    assert_abs_diff_eq!(scaled_a, scaled_b, epsilon = 1e-12);
}

#[test]
fn discrete_mixture_entropy_is_deterministic_across_repeated_calls() {
    let dists = [
        Entropy::new_discrete(Array1::from(
            (0..240).map(|i| (i * 17) % 29).collect::<Vec<_>>(),
        )),
        Entropy::new_discrete(Array1::from(
            (0..240).map(|i| (i * 13 + 5) % 31).collect::<Vec<_>>(),
        )),
        Entropy::new_discrete(Array1::from(
            (0..240).map(|i| (i * 7 + 11) % 23).collect::<Vec<_>>(),
        )),
    ];
    let weights = [0.2, 0.3, 0.5];
    let first = jsd(&dists, Some(&weights)).expect("valid weighted JSD inputs");
    for _ in 0..50 {
        let next = jsd(&dists, Some(&weights)).expect("valid weighted JSD inputs");
        assert_eq!(first.to_bits(), next.to_bits());
    }
}

#[test]
fn discrete_large_support_mixture_entropy_is_deterministic() {
    // The union of supports exceeds the stack term buffer and exercises the
    // heap fallback while preserving deterministic sorted summation.
    let dists = [
        Entropy::new_discrete(Array1::from((0..128).collect::<Vec<i32>>())),
        Entropy::new_discrete(Array1::from((64..192).collect::<Vec<i32>>())),
    ];
    let weights = [0.25, 0.75];
    let first = jsd(&dists, Some(&weights)).expect("valid large-support JSD inputs");
    assert!(first.is_finite());
    for _ in 0..20 {
        let next = jsd(&dists, Some(&weights)).expect("valid large-support JSD inputs");
        assert_eq!(first.to_bits(), next.to_bits());
    }
}

#[test]
fn kernel_empty_and_single_inputs() {
    let empty_1d: [Array1<f64>; 0] = [];
    let empty_2d: [Array2<f64>; 0] = [];
    assert_eq!(
        jsd_kernel_1d(&empty_1d, 1.0, "gaussian"),
        Err(JsdError::EmptyInputs)
    );
    assert_eq!(
        jsd_kernel_nd::<2>(&empty_2d, 1.0, "gaussian"),
        Err(JsdError::EmptyInputs)
    );
    // Empty input precedes configuration validation.
    assert_eq!(
        jsd_kernel_1d(&empty_1d, 0.0, "unsupported"),
        Err(JsdError::EmptyInputs)
    );

    let x = array![1.0, 2.0, 3.0];
    assert_eq!(jsd_kernel_1d(std::slice::from_ref(&x), 1.0, "box"), Ok(0.0));
    assert_eq!(
        jsd_kernel_1d(std::slice::from_ref(&x), 1.0, "gaussian"),
        Ok(0.0)
    );
    // A one-sample Gaussian input would fail construction, but single inputs
    // return zero after validation without building an estimator.
    assert_eq!(jsd_kernel_1d(&[array![1.0]], 1.0, "gaussian"), Ok(0.0));
    // Constant data would be EffectiveRankZero under Gaussian construction.
    assert_eq!(jsd_kernel_1d(&[array![1.0, 1.0]], 1.0, "gaussian"), Ok(0.0));

    let x2 = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.5]).unwrap();
    assert_eq!(
        jsd_kernel_nd::<2>(std::slice::from_ref(&x2), 1.0, "box"),
        Ok(0.0)
    );
    assert_eq!(
        jsd_kernel_nd::<2>(
            &[Array2::from_shape_vec((1, 2), vec![0.0, 1.0]).unwrap()],
            1.0,
            "gaussian"
        ),
        Ok(0.0)
    );
}

#[test]
fn kernel_nd_zero_dimensions_is_rejected_for_all_input_counts() {
    let empty: [Array2<f64>; 0] = [];
    assert_eq!(
        jsd_kernel_nd::<0>(&empty, 1.0, "box"),
        Err(JsdError::ZeroDimensions)
    );
    // Zero dimensionality is rejected before configuration and input checks.
    assert_eq!(
        jsd_kernel_nd::<0>(&empty, 0.0, "unsupported"),
        Err(JsdError::ZeroDimensions)
    );

    let one = Array2::<f64>::zeros((3, 0));
    let multiple = [Array2::<f64>::zeros((2, 0)), Array2::<f64>::zeros((3, 0))];
    for kernel in ["box", "gaussian"] {
        let one_outcome = catch_unwind(AssertUnwindSafe(|| {
            jsd_kernel_nd::<0>(std::slice::from_ref(&one), 1.0, kernel)
        }));
        assert!(one_outcome.is_ok(), "jsd_kernel_nd::<0> must not panic");
        assert_eq!(one_outcome.unwrap(), Err(JsdError::ZeroDimensions));

        let multiple_outcome = catch_unwind(AssertUnwindSafe(|| {
            jsd_kernel_nd::<0>(&multiple, 1.0, kernel)
        }));
        assert!(
            multiple_outcome.is_ok(),
            "jsd_kernel_nd::<0> must not panic"
        );
        assert_eq!(multiple_outcome.unwrap(), Err(JsdError::ZeroDimensions));
    }

    let message = JsdError::ZeroDimensions.to_string();
    assert!(message.contains("dimension"));
    assert!(message.contains('0'));
}

#[test]
fn kernel_configuration_validation_precedes_data_validation() {
    let empty = Array1::<f64>::zeros(0);
    assert_eq!(
        jsd_kernel_1d(&[empty.clone(), empty.clone()], 0.0, "box"),
        Err(JsdError::Kernel(KernelError::InvalidBandwidth {
            bandwidth: 0.0,
        }))
    );
    assert_eq!(
        jsd_kernel_1d(std::slice::from_ref(&empty), -1.0, "box"),
        Err(JsdError::Kernel(KernelError::InvalidBandwidth {
            bandwidth: -1.0,
        }))
    );
    assert!(matches!(
        jsd_kernel_1d(std::slice::from_ref(&empty), f64::NAN, "box"),
        Err(JsdError::Kernel(KernelError::InvalidBandwidth { bandwidth })) if bandwidth.is_nan()
    ));
    assert_eq!(
        jsd_kernel_1d(std::slice::from_ref(&empty), f64::INFINITY, "box"),
        Err(JsdError::Kernel(KernelError::InvalidBandwidth {
            bandwidth: f64::INFINITY,
        }))
    );
    assert_eq!(
        jsd_kernel_1d(std::slice::from_ref(&empty), 1.0, "epanechnikov"),
        Err(JsdError::Kernel(KernelError::UnsupportedKernel {
            kernel_type: "epanechnikov".to_string(),
        }))
    );
    assert_eq!(
        jsd_kernel_nd::<2>(
            &[Array2::from_shape_vec((0, 1), Vec::<f64>::new()).unwrap()],
            0.0,
            "box"
        ),
        Err(JsdError::Kernel(KernelError::InvalidBandwidth {
            bandwidth: 0.0,
        }))
    );

    let x = array![1.0, 2.0, 3.0];
    let y = array![2.0, 3.0, 4.0];
    assert!(jsd_kernel_1d(&[x, y], 1.0, "GAUSSIAN").is_ok());
}

#[test]
fn kernel_1d_rejects_empty_and_nonfinite_data_in_order() {
    let valid = array![1.0, 2.0, 3.0];
    let empty = Array1::<f64>::zeros(0);
    assert_eq!(
        jsd_kernel_1d(&[empty.clone(), valid.clone()], 1.0, "box"),
        Err(JsdError::EmptyData { input: 0 })
    );
    assert_eq!(
        jsd_kernel_1d(&[valid, empty], 1.0, "box"),
        Err(JsdError::EmptyData { input: 1 })
    );
    assert_eq!(
        jsd_kernel_1d(&[Array1::zeros(0)], 1.0, "box"),
        Err(JsdError::EmptyData { input: 0 })
    );

    let mut with_nan = array![1.0, 2.0, 3.0];
    with_nan[1] = f64::NAN;
    assert!(matches!(
        jsd_kernel_1d(&[array![1.0, 2.0], with_nan], 1.0, "box"),
        Err(JsdError::NonFiniteInput {
            input: 1,
            row: 1,
            column: 0,
        })
    ));

    let mut with_inf = array![1.0, 1.0, 1.0];
    with_inf[2] = f64::INFINITY;
    assert_eq!(
        jsd_kernel_1d(&[with_inf.clone()], 1.0, "box"),
        Err(JsdError::NonFiniteInput {
            input: 0,
            row: 2,
            column: 0,
        })
    );
    // First input is fully validated before the second input.
    assert_eq!(
        jsd_kernel_1d(&[with_inf, Array1::zeros(0)], 1.0, "box"),
        Err(JsdError::NonFiniteInput {
            input: 0,
            row: 2,
            column: 0,
        })
    );
}

#[test]
fn kernel_nd_rejects_dimensions_before_empty_rows_and_reports_indices() {
    let wrong_dims = Array2::<f64>::zeros((0, 1));
    assert_eq!(
        jsd_kernel_nd::<2>(&[wrong_dims], 1.0, "box"),
        Err(JsdError::DimensionMismatch {
            input: 0,
            expected: 2,
            actual: 1,
        })
    );
    let empty_rows = Array2::<f64>::zeros((0, 2));
    assert_eq!(
        jsd_kernel_nd::<2>(&[empty_rows], 1.0, "box"),
        Err(JsdError::EmptyData { input: 0 })
    );

    let good = Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 1.0, 1.0]).unwrap();
    let wrong_second = Array2::from_shape_vec((2, 3), vec![0.0; 6]).unwrap();
    assert_eq!(
        jsd_kernel_nd::<2>(&[good.clone(), wrong_second], 1.0, "box"),
        Err(JsdError::DimensionMismatch {
            input: 1,
            expected: 2,
            actual: 3,
        })
    );

    let mut bad_value = Array2::from_shape_vec((3, 2), vec![0.0; 6]).unwrap();
    bad_value[[2, 1]] = f64::NAN;
    assert!(matches!(
        jsd_kernel_nd::<2>(&[good.clone(), bad_value], 1.0, "box"),
        Err(JsdError::NonFiniteInput {
            input: 1,
            row: 2,
            column: 1,
        })
    ));

    let mut bad_first = Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 1.0, 1.0]).unwrap();
    bad_first[[1, 0]] = f64::NEG_INFINITY;
    assert_eq!(
        jsd_kernel_nd::<2>(&[bad_first, Array2::<f64>::zeros((0, 2))], 1.0, "box"),
        Err(JsdError::NonFiniteInput {
            input: 0,
            row: 1,
            column: 0,
        })
    );
}

#[test]
fn kernel_gaussian_failures_are_wrapped() {
    // Marginal with one sample: pooled is valid, then the first marginal fails.
    let one_sample = array![1.0];
    let spread = array![2.0, 3.0, 4.0];
    assert_eq!(
        jsd_kernel_1d(&[one_sample, spread], 1.0, "gaussian"),
        Err(JsdError::Kernel(KernelError::TooFewSamples {
            n_samples: 1,
            minimum: 2,
        }))
    );

    // Pooled constant data has zero effective covariance rank.
    let constant = array![1.0, 1.0];
    assert_eq!(
        jsd_kernel_1d(&[constant.clone(), constant], 1.0, "gaussian"),
        Err(JsdError::Kernel(KernelError::EffectiveRankZero))
    );

    // Marginal constant data fails after a valid pooled construction.
    let varying = array![2.0, 3.0, 4.0];
    assert_eq!(
        jsd_kernel_1d(&[array![1.0, 1.0], varying], 1.0, "gaussian"),
        Err(JsdError::Kernel(KernelError::EffectiveRankZero))
    );

    // Multivariate pooled constant data also reports rank zero.
    let constant_2d = Array2::from_shape_vec((3, 2), vec![5.0; 6]).unwrap();
    assert_eq!(
        jsd_kernel_nd::<2>(&[constant_2d.clone(), constant_2d], 1.0, "gaussian"),
        Err(JsdError::Kernel(KernelError::EffectiveRankZero))
    );
}

#[test]
fn kernel_unequal_length_pooled_and_marginal_semantics() {
    let x = array![1.0, 2.0, 2.5, 4.0, 5.0];
    let y = array![1.5, 2.2, 3.0, 4.4, 5.5, 6.0, 6.8, 7.5, 8.0];
    let bandwidth = 1.0;
    for kernel in ["box", "gaussian"] {
        let pooled_data: Array1<f64> = x.iter().chain(y.iter()).copied().collect::<Vec<_>>().into();
        let h_pooled = KernelEntropy::<1>::try_new_with_kernel_type(
            pooled_data,
            kernel.to_string(),
            bandwidth,
        )
        .expect("valid pooled estimator")
        .global_value();
        let h_x =
            KernelEntropy::<1>::try_new_with_kernel_type(x.clone(), kernel.to_string(), bandwidth)
                .expect("valid x estimator")
                .global_value();
        let h_y =
            KernelEntropy::<1>::try_new_with_kernel_type(y.clone(), kernel.to_string(), bandwidth)
                .expect("valid y estimator")
                .global_value();
        let expected = h_pooled - 0.5 * (h_x + h_y);
        let actual = jsd_kernel_1d(&[x.clone(), y.clone()], bandwidth, kernel)
            .expect("valid kernel JSD inputs");
        assert_abs_diff_eq!(actual, expected, epsilon = 1e-12);
    }

    // Unequal sample counts make the pooled estimate sample-count weighted
    // while marginal entropies get uniform weights. The result can be negative.
    let many_clustered = Array1::from(vec![0.0; 100]);
    let few_spread = array![-10.0, 10.0];
    let negative = jsd_kernel_1d(&[many_clustered, few_spread], 1.0, "box")
        .expect("valid unequal-length kernel JSD inputs");
    assert!(
        negative < 0.0,
        "expected negative unequal-length kernel JSD, got {negative}"
    );
}

#[test]
fn kernel_nd_unequal_length_pooled_and_marginal_semantics() {
    let x = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 1.0, 0.2, 0.3, 1.2, 1.4, 1.0]).unwrap();
    let y = Array2::from_shape_vec(
        (7, 2),
        vec![
            0.2, 0.1, 0.9, 0.4, 1.1, 0.8, 0.4, 1.4, 1.6, 1.3, 2.1, 0.7, 2.4, 1.9,
        ],
    )
    .unwrap();
    let bandwidth = 1.0;
    for kernel in ["box", "gaussian"] {
        let mut pooled_values = Vec::new();
        for row in x.rows() {
            pooled_values.extend(row.iter().copied());
        }
        for row in y.rows() {
            pooled_values.extend(row.iter().copied());
        }
        let pooled_data =
            Array2::from_shape_vec((x.nrows() + y.nrows(), 2), pooled_values).unwrap();
        let h_pooled = KernelEntropy::<2>::try_new_with_kernel_type(
            pooled_data,
            kernel.to_string(),
            bandwidth,
        )
        .expect("valid pooled 2D estimator")
        .global_value();
        let h_x =
            KernelEntropy::<2>::try_new_with_kernel_type(x.clone(), kernel.to_string(), bandwidth)
                .expect("valid x 2D estimator")
                .global_value();
        let h_y =
            KernelEntropy::<2>::try_new_with_kernel_type(y.clone(), kernel.to_string(), bandwidth)
                .expect("valid y 2D estimator")
                .global_value();
        let expected = h_pooled - 0.5 * (h_x + h_y);
        let actual = jsd_kernel_nd::<2>(&[x.clone(), y.clone()], bandwidth, kernel)
            .expect("valid 2D kernel JSD inputs");
        assert_abs_diff_eq!(actual, expected, epsilon = 1e-12);
    }

    // Unequal sample counts make the pooled estimate sample-count weighted
    // while marginal entropies get uniform weights. The result can be negative.
    let many_clustered = Array2::<f64>::zeros((100, 2));
    let few_spread = Array2::from_shape_vec((2, 2), vec![-10.0, -10.0, 10.0, 10.0]).unwrap();
    let negative = jsd_kernel_nd::<2>(&[many_clustered, few_spread], 1.0, "box")
        .expect("valid unequal-length 2D kernel JSD inputs");
    assert!(
        negative < 0.0,
        "expected negative unequal-length 2D kernel JSD, got {negative}"
    );
}

#[test]
fn jsd_error_traits_and_display() {
    let variants = [
        (JsdError::EmptyInputs, "at least one"),
        (
            JsdError::WeightsLengthMismatch {
                expected: 2,
                actual: 1,
            },
            "expected 2",
        ),
        (
            JsdError::NonFiniteWeight {
                index: 1,
                value: f64::NAN,
            },
            "index 1",
        ),
        (
            JsdError::NegativeWeight {
                index: 2,
                value: -0.5,
            },
            "non-negative",
        ),
        (JsdError::InvalidWeightSum { sum: 0.0 }, "positive sum"),
        (JsdError::EmptyData { input: 3 }, "input 3"),
        (JsdError::ZeroDimensions, "at least 1"),
        (
            JsdError::DimensionMismatch {
                input: 1,
                expected: 2,
                actual: 3,
            },
            "expected 2",
        ),
        (
            JsdError::NonFiniteInput {
                input: 1,
                row: 2,
                column: 1,
            },
            "row 2",
        ),
        (
            JsdError::Kernel(KernelError::InvalidBandwidth { bandwidth: 0.0 }),
            "kernel JSD failed",
        ),
        (JsdError::SampleCountOverflow, "overflow"),
    ];

    for (error, needle) in &variants {
        let text = error.to_string();
        assert!(
            text.contains(needle),
            "display for {error:?} was {text:?}, expected to contain {needle:?}"
        );
        let as_error: &dyn std::error::Error = error;
        assert_eq!(as_error.to_string(), text);
        assert!(as_error.source().is_none());
    }

    let converted: JsdError = KernelError::EmptyData.into();
    assert_eq!(converted, JsdError::Kernel(KernelError::EmptyData));
    assert!(converted.to_string().contains("non-empty data"));
}

#[test]
fn jsd_invalid_inputs_do_not_panic() {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let empty_discrete: [DiscreteEntropy; 0] = [];
        let _ = jsd(&empty_discrete, None);

        for weights in [
            Some(&[0.5][..]),
            Some(&[0.0, 0.0][..]),
            Some(&[0.5, f64::NAN][..]),
            Some(&[0.5, -1.0][..]),
            Some(&[f64::MAX, f64::MAX][..]),
        ] {
            let p = Entropy::new_discrete(array![0, 0, 1, 1]);
            let q = Entropy::new_discrete(array![0, 1, 1, 1]);
            let _ = jsd(&[p, q], weights);
        }

        let empty_1d: [Array1<f64>; 0] = [];
        let empty_2d: [Array2<f64>; 0] = [];
        let _ = jsd_kernel_1d(&empty_1d, 1.0, "box");
        let _ = jsd_kernel_nd::<2>(&empty_2d, 1.0, "box");
        let _ = jsd_kernel_1d(&[Array1::zeros(0), Array1::zeros(0)], 1.0, "gaussian");
        let bad_nd = Array2::from_shape_vec((1, 3), vec![f64::NAN, 0.0, 1.0]).unwrap();
        let _ = jsd_kernel_nd::<2>(&[bad_nd], 1.0, "gaussian");
        let zero_nd = [Array2::<f64>::zeros((2, 0)), Array2::<f64>::zeros((3, 0))];
        let _ = jsd_kernel_nd::<0>(&zero_nd, 1.0, "box");
        let _ = jsd_kernel_nd::<0>(&zero_nd, 1.0, "gaussian");
        let _ = jsd_kernel_1d(&[array![1.0], array![2.0, 3.0]], 1.0, "gaussian");
        let _ = jsd_kernel_1d(&[array![1.0, 2.0], array![3.0, 4.0]], 0.0, "box");
        let _ = jsd_kernel_1d(&[array![1.0, 2.0], array![3.0, 4.0]], 1.0, "nope");
    }));
    assert!(outcome.is_ok(), "invalid JSD inputs must not panic");
}
