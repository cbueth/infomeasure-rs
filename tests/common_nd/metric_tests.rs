// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use approx::assert_abs_diff_eq;
use infomeasure::estimators::approaches::common_nd::MinkowskiP;
use std::panic;

#[test]
fn metric_validation_classification_and_conversions() {
    assert_eq!(MinkowskiP::new(1.0), MinkowskiP::ONE);
    assert_eq!(MinkowskiP::new(2.0), MinkowskiP::TWO);
    assert_eq!(MinkowskiP::new(3.0), MinkowskiP::THREE);
    assert_eq!(MinkowskiP::new(f64::INFINITY), MinkowskiP::INF);
    assert_eq!(MinkowskiP::new(1.5).p(), 1.5);
    assert_eq!(MinkowskiP::new(2.5).p(), 2.5);
    for metric in [
        MinkowskiP::ONE,
        MinkowskiP::TWO,
        MinkowskiP::THREE,
        MinkowskiP::INF,
        MinkowskiP::new(1.5),
    ] {
        assert_eq!(MinkowskiP::new(metric.p()), metric);
    }

    assert!(MinkowskiP::TWO.gpu_supported());
    assert!(MinkowskiP::INF.gpu_supported());
    assert!(!MinkowskiP::ONE.gpu_supported());
    assert!(!MinkowskiP::THREE.gpu_supported());
    assert!(!MinkowskiP::new(1.5).gpu_supported());

    assert_eq!(MinkowskiP::from_chebyshev(true), MinkowskiP::INF);
    assert_eq!(MinkowskiP::from_chebyshev(false), MinkowskiP::TWO);

    for invalid in [f64::NAN, 0.0, 0.5, -1.0, f64::NEG_INFINITY] {
        assert!(!MinkowskiP::is_valid(invalid));
        assert!(MinkowskiP::try_new(invalid).is_err());
        assert!(panic::catch_unwind(|| MinkowskiP::new(invalid)).is_err());
    }
    assert!(MinkowskiP::is_valid(1.0));
    assert!(MinkowskiP::is_valid(f64::INFINITY));
    assert!(MinkowskiP::try_new(1.5).is_ok());

    // +inf is canonicalized to the specialized Inf variant, including distance
    // semantics (regression check for a raw General(+inf) slipping through).
    let inf = MinkowskiP::new(f64::INFINITY);
    assert_eq!(inf, MinkowskiP::INF);
    assert!(inf.is_chebyshev());
    assert!(!inf.is_euclidean());
    assert_eq!(inf.p(), f64::INFINITY);
    assert_eq!(inf.distance(&[2.0], &[0.0]), 2.0);
}

#[test]
fn helper_aliases_match() {
    let metric = MinkowskiP::new(1.5);
    assert_eq!(metric.radius_power(2.0), metric.powered_radius(2.0));
    assert_eq!(MinkowskiP::validate(1.5).unwrap(), metric);
    assert!(MinkowskiP::validate(0.5).is_err());
}

#[test]
fn distances_powered_helpers_and_radii() {
    let a: [f64; 3] = [0.0, 1.0, -2.0];
    let b: [f64; 3] = [1.0, 3.0, 2.0];

    for p in [1.0, 1.5, 2.0, 2.5, 3.0, f64::INFINITY] {
        let metric = MinkowskiP::new(p);
        let diffs: [f64; 3] = [1.0, 2.0, 4.0];

        if p.is_infinite() {
            assert_abs_diff_eq!(metric.powered_distance(&a, &b), 4.0, epsilon = 1e-12);
            assert_abs_diff_eq!(metric.distance(&a, &b), 4.0, epsilon = 1e-12);
            assert_abs_diff_eq!(metric.root(4.0), 4.0, epsilon = 1e-12);
            assert_abs_diff_eq!(metric.powered_radius(3.0), 3.0, epsilon = 1e-12);
            assert_eq!(metric.p(), f64::INFINITY);
        } else {
            let powered_expected = diffs.iter().map(|d| d.powf(p)).sum::<f64>();
            let distance_expected = powered_expected.powf(1.0 / p);
            assert_abs_diff_eq!(
                metric.powered_distance(&a, &b),
                powered_expected,
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(metric.distance(&a, &b), distance_expected, epsilon = 1e-12);
            assert_abs_diff_eq!(
                metric.root(powered_expected),
                distance_expected,
                epsilon = 1e-12
            );
            let radius = 2.75;
            assert_abs_diff_eq!(
                metric.powered_radius(radius),
                radius.powf(p),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(
                metric.root(metric.powered_radius(radius)),
                radius,
                epsilon = 1e-12
            );
            assert_eq!(metric.p(), p);
        }
    }
}

#[test]
fn powered_lower_bound_is_below_every_box_point() {
    let lo: [f64; 2] = [0.5, -1.0];
    let hi: [f64; 2] = [2.0, 3.0];
    let queries = [[1.0, 1.0], [-2.0, 4.0], [5.0, -3.0], [0.5, 3.0]];
    let corners = [
        [0.5, -1.0],
        [0.5, 3.0],
        [2.0, -1.0],
        [2.0, 3.0],
        [1.25, 0.5],
    ];

    for p in [1.0, 1.5, 2.0, 3.0, f64::INFINITY] {
        let metric = MinkowskiP::new(p);
        for query in &queries {
            let lower = metric.powered_lower_bound(&lo, &hi, query);
            assert!(lower >= 0.0);
            for corner in &corners {
                let d = metric.powered_distance(corner, query);
                assert!(
                    lower <= d + 1e-12,
                    "p={p} query={query:?} lower={lower} > point={d}"
                );
            }
        }
    }
}
