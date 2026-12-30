// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use approx::assert_abs_diff_eq;
use infomeasure::estimators::approaches::discrete::mle::DiscreteEntropy;
use infomeasure::estimators::approaches::ordinal::ordinal_estimator::OrdinalEntropy;
use infomeasure::estimators::composite_measures::jsd;
use infomeasure::estimators::{GlobalValue, LocalValues, ProbabilityMass};
use ndarray::Array1;

#[test]
fn ordinal_basic_patterns_and_entropy() {
    // Series: [1,2,3,2,1], order=2, step_size=1
    // Windows: [1,2] -> [0,1] code 0
    //          [2,3] -> [0,1] code 0
    //          [3,2] -> [1,0] code 1
    //          [2,1] -> [1,0] code 1
    // codes -> [0,0,1,1] => p={0:0.5, 1:0.5} => H=ln 2
    let series: Array1<f64> = Array1::from(vec![1.0, 2.0, 3.0, 2.0, 1.0]);
    let ord = OrdinalEntropy::new(series.clone(), 2);
    let h = ord.global_value();
    assert_abs_diff_eq!(h, (2.0_f64).ln(), epsilon = 1e-12);

    // Local mean equals global
    let lm = ord.local_values().mean().unwrap();
    assert_abs_diff_eq!(h, lm, epsilon = 1e-12);
}

#[test]
fn ordinal_order_two_tie_mapping_matches_python() {
    // Series [1,1,2,2] with order 2 and step size 1 maps ties and descending
    // comparisons to (1, 0). Windows map to (1, 0), (0, 1), (1, 0).
    let series: Array1<f64> = Array1::from(vec![1.0, 1.0, 2.0, 2.0]);
    let ord = OrdinalEntropy::new(series, 2);
    let h = ord.global_value();
    let expected =
        -((2.0_f64 / 3.0) * (2.0_f64 / 3.0).ln() + (1.0_f64 / 3.0) * (1.0_f64 / 3.0).ln());
    assert_abs_diff_eq!(h, expected, epsilon = 1e-12);
}

#[test]
fn ordinal_insufficient_length_yields_zero_entropy() {
    // N=3, order=4, step_size=1 => no windows
    let series: Array1<f64> = Array1::from(vec![1.0, 2.0, 3.0]);
    // Should not panic; entropy should be 0 and local values empty
    let ord = OrdinalEntropy::new(series, 4);
    assert_eq!(ord.local_values().len(), 0);
    assert_abs_diff_eq!(ord.global_value(), 0.0, epsilon = 1e-12);
}

#[test]
fn ordinal_order_limit_no_panic_over_12() {
    // With remapped codes, orders up to 20 should work (Lehmer code u64 safety limit)
    let series: Array1<f64> = Array1::from((0..30).map(|x| x as f64).collect::<Vec<_>>());
    // order=13 should no longer panic
    let ord = OrdinalEntropy::new(series.clone(), 13);
    // Ensure we produced the expected number of windows: n - (m-1)
    let expected_windows = series.len() - (13 - 1);
    assert_eq!(ord.local_values().len(), expected_windows);
    // Entropy should be finite (monotonic series -> single pattern => 0.0)
    assert_abs_diff_eq!(ord.global_value(), 0.0, epsilon = 1e-12);
}

#[test]
fn ordinal_entropy_matches_simple_codes_pmf_and_local_mean() {
    // Series [3, 1, 2, 5, 4] with order 3 step 1 uses the order-3 boolean
    // comparison mapping. Its simple-path codes are [4, 0, 1].
    let series: Array1<f64> = Array1::from(vec![3.0, 1.0, 2.0, 5.0, 4.0]);
    let ord = OrdinalEntropy::new(series, 3);
    let local = ord.local_values();
    let h_ord = ord.global_value();

    let disc = DiscreteEntropy::new(Array1::from(vec![4, 0, 1]));
    assert_abs_diff_eq!(h_ord, disc.global_value(), epsilon = 1e-12);

    let pmf = ord.pmf();
    let h_pmf = -pmf
        .values()
        .filter(|&&probability| probability > 0.0)
        .map(|&probability| probability * probability.ln())
        .sum::<f64>();
    assert_abs_diff_eq!(h_ord, h_pmf, epsilon = 1e-12);
    assert_abs_diff_eq!(h_ord, local.mean().unwrap_or(0.0), epsilon = 1e-12);
}

#[test]
fn ordinal_order_one_uses_constant_key() {
    let series: Array1<f64> = Array1::from(vec![3.0, 1.0, 4.0, 2.0]);
    let ord = OrdinalEntropy::new(series, 1);
    assert_abs_diff_eq!(ord.global_value(), 0.0, epsilon = 1e-12);
    assert_eq!(ord.local_values().len(), 4);
    assert!(ord.local_values().iter().all(|&value| value == 0.0));

    let pmf = ord.pmf();
    assert_eq!(pmf.len(), 1);
    let (key, probability) = pmf.iter().next().expect("order one has one key");
    assert_eq!(key.len(), 1);
    assert_eq!(key.lehmer_code(), Some(0));
    assert_abs_diff_eq!(*probability, 1.0, epsilon = 1e-12);
}

#[test]
fn ordinal_pmf_keys_are_canonical_across_first_occurrence() {
    let cases = [
        (
            vec![1.0, 1.0, 1.0, 1.0, 2.0],
            vec![1.0, 2.0, 1.0, 1.0, 1.0],
            2,
        ),
        (
            vec![1.0, 1.0, 1.0, 2.0, 1.0],
            vec![1.0, 1.0, 2.0, 1.0, 1.0],
            3,
        ),
    ];
    for (a, b, order) in cases {
        let p = OrdinalEntropy::new(Array1::from(a), order);
        let q = OrdinalEntropy::new(Array1::from(b), order);
        let pmf_p = p.pmf();
        let pmf_q = q.pmf();
        assert_eq!(pmf_p.len(), pmf_q.len());
        for (key, probability) in pmf_p.iter() {
            assert_abs_diff_eq!(
                *probability,
                *pmf_q
                    .get(key)
                    .expect("canonical key must exist in the second distribution"),
                epsilon = 1e-12
            );
        }
        assert_abs_diff_eq!(
            jsd(&[p, q], None).expect("valid ordinal JSD inputs"),
            0.0,
            epsilon = 1e-12
        );
    }
}

#[test]
fn ordinal_single_window_pmf_key_uses_full_series_argsort() {
    let p = OrdinalEntropy::new_with_step(Array1::from(vec![1.0, 2.0, 3.0]), 2, 2);
    let q = OrdinalEntropy::new_with_step(Array1::from(vec![2.0, 1.0, 3.0]), 2, 2);
    let pmf_p = p.pmf();
    let pmf_q = q.pmf();
    let (key_p, _) = pmf_p.iter().next().expect("single window has one key");
    let (key_q, _) = pmf_q.iter().next().expect("single window has one key");
    assert_eq!(key_p.len(), 3);
    assert_eq!(key_q.len(), 3);
    assert_eq!(key_p.lehmer_code(), Some(0));
    assert_eq!(key_q.lehmer_code(), Some(2));
    assert_ne!(key_p, key_q);
    assert_abs_diff_eq!(
        jsd(&[p, q], None).expect("valid ordinal JSD inputs"),
        2.0_f64.ln(),
        epsilon = 1e-12
    );
}

#[test]
fn ordinal_canonical_keys_follow_python_pattern_length_semantics() {
    let one = OrdinalEntropy::new(Array1::from(vec![1.0, 2.0]), 1);
    let order_two_step_one = OrdinalEntropy::new_with_step(Array1::from(vec![1.0, 2.0, 3.0]), 2, 1);
    let order_two_step_two = OrdinalEntropy::new_with_step(Array1::from(vec![1.0, 2.0, 3.0]), 2, 2);
    let order_three = OrdinalEntropy::new(Array1::from(vec![1.0, 2.0, 3.0]), 3);

    let key_one = one.pmf().into_keys().next().expect("order one key");
    let key_step_one = order_two_step_one
        .pmf()
        .into_keys()
        .next()
        .expect("order two key");
    let key_step_two = order_two_step_two
        .pmf()
        .into_keys()
        .next()
        .expect("single-window order two key");
    let key_three = order_three
        .pmf()
        .into_keys()
        .next()
        .expect("order three key");

    assert_eq!(key_one.len(), 1);
    assert_eq!(key_step_one.len(), 2);
    assert_eq!(key_step_two.len(), 3);
    assert_eq!(key_three.len(), 3);
    assert_ne!(key_one, key_step_one);
    assert_ne!(key_step_one, key_three);
    assert_eq!(key_step_two, key_three);

    // Ordinary order-2 step-1 patterns do not merge with order-3 keys.
    assert_abs_diff_eq!(
        jsd(&[order_two_step_one, order_three], None).expect("valid ordinal JSD inputs"),
        2.0_f64.ln(),
        epsilon = 1e-12
    );

    // A step-2 single-window estimator keys the full length-3 argsort, which
    // Python also merges with an order-3 single-window tuple key.
    let order_three_for_merge = OrdinalEntropy::new(Array1::from(vec![1.0, 2.0, 3.0]), 3);
    assert_abs_diff_eq!(
        jsd(&[order_two_step_two, order_three_for_merge], None).expect("valid ordinal JSD inputs"),
        0.0,
        epsilon = 1e-12
    );
}

#[test]
fn ordinal_order_twenty_supported_and_twenty_one_panics() {
    let series = Array1::from_iter((0..22).map(|i| i as f64));
    let ord = OrdinalEntropy::new(series.clone(), 20);
    assert_eq!(ord.local_values().len(), 3);
    assert_abs_diff_eq!(ord.global_value(), 0.0, epsilon = 1e-12);

    let panic = std::panic::catch_unwind(|| OrdinalEntropy::new(series, 21));
    assert!(panic.is_err(), "order above 20 must be rejected");
}

#[test]
fn ordinal_stable_false_small_window_ties_match_stable_true() {
    let series = Array1::from(vec![1.0, 1.0, 3.0, 2.0, 2.0, 1.0, 4.0, 2.0]);
    for order in [4usize, 5] {
        let stable = OrdinalEntropy::new_with_step_and_stable(series.clone(), order, 1, true);
        let default = OrdinalEntropy::new_with_step_and_stable(series.clone(), order, 1, false);
        assert_abs_diff_eq!(
            stable.global_value(),
            default.global_value(),
            epsilon = 1e-12
        );
        assert_eq!(stable.local_values(), default.local_values());
        assert_eq!(stable.pmf(), default.pmf());
    }
}

#[test]
fn ordinal_high_order_ties_stable_true_parity_policy() {
    let mut values: Vec<f64> = (0..21).map(|i| (i % 5) as f64).collect();
    values[20] = 1.0;
    let series = Array1::from(values);
    let stable = OrdinalEntropy::new_with_step_and_stable(series.clone(), 17, 1, true);
    assert_eq!(stable.local_values().len(), 5);
    assert!(stable.global_value().is_finite());
    assert_eq!(stable.pmf().values().sum::<f64>(), 1.0);

    // stable=false with order >= 17 and ties is documented as not guaranteed
    // to match NumPy default argsort tie ordering. Core still constructs a
    // valid distribution without panicking.
    let default = OrdinalEntropy::new_with_step_and_stable(series, 17, 1, false);
    assert_eq!(default.local_values().len(), 5);
    assert_abs_diff_eq!(default.pmf().values().sum::<f64>(), 1.0, epsilon = 1e-12);
}
