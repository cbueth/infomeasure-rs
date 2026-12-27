// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small timing smoke for the metric-aware expfam paths.
//!
//! Compares the specialized `p = 1, 2, 3, inf` KD-tree paths and the runtime
//! arbitrary-`p` path (`p = 1.5`) for KL entropy and KSG mutual information.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use infomeasure::estimators::approaches::expfam::kozachenko_leonenko::KozachenkoLeonenkoEntropy;
use infomeasure::estimators::approaches::expfam::ksg::KsgMutualInformation2;
use infomeasure::estimators::traits::GlobalValue;
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use std::hint::black_box;
use std::time::Duration;

fn gaussian_nd(n: usize, dims: usize, seed: u64) -> Array2<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    Array2::from_shape_fn((n, dims), |_| normal.sample(&mut rng))
}

fn correlated_series(n: usize, seed: u64) -> (Array1<f64>, Array1<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let a: f64 = normal.sample(&mut rng);
        let b: f64 = normal.sample(&mut rng);
        x.push(a);
        y.push(0.5 * a + 0.75_f64.sqrt() * b);
    }
    (Array1::from(x), Array1::from(y))
}

fn bench_kl_metrics(c: &mut Criterion) {
    let mut group = c.benchmark_group("minkowski_kl");
    group.measurement_time(Duration::from_secs(2));

    let data = gaussian_nd(1500, 2, 42);
    for (label, p) in [
        ("p1", 1.0),
        ("p1_5", 1.5),
        ("p2", 2.0),
        ("p3", 3.0),
        ("pinf", f64::INFINITY),
    ] {
        group.bench_with_input(BenchmarkId::new(label, data.nrows()), &data, |b, data| {
            b.iter_with_setup(
                || data.clone(),
                |data| {
                    let est = KozachenkoLeonenkoEntropy::<2>::new(data, 4, 0.0).with_minkowski_p(p);
                    black_box(est.global_value())
                },
            );
        });
    }
    group.finish();
}

fn bench_ksg_metrics(c: &mut Criterion) {
    let mut group = c.benchmark_group("minkowski_ksg_mi");
    group.measurement_time(Duration::from_secs(2));

    let (x, y) = correlated_series(1500, 43);
    let series = [
        x.insert_axis(ndarray::Axis(1)),
        y.insert_axis(ndarray::Axis(1)),
    ];
    for (label, p) in [
        ("p1", 1.0),
        ("p1_5", 1.5),
        ("p2", 2.0),
        ("p3", 3.0),
        ("pinf", f64::INFINITY),
    ] {
        group.bench_with_input(
            BenchmarkId::new(label, series[0].nrows()),
            &series,
            |b, series| {
                b.iter_with_setup(
                    || series.clone(),
                    |series| {
                        let est = KsgMutualInformation2::<2, 1, 1>::new(&series, 4, 0.0)
                            .with_minkowski_p(p);
                        black_box(est.global_value())
                    },
                );
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_kl_metrics, bench_ksg_metrics);
criterion_main!(benches);
