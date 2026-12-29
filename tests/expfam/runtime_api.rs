// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "expfam-runtime")]

//! Tests for the runtime-dimensional exponential-family entropy API.

use super::runtime_support::{
    NoiseVariants, assert_noise_overflow, assert_policy_and_alt_bits_equal,
    assert_seeded_noise_contract, pre_noise_blocks, views,
};
use approx::assert_abs_diff_eq;
use infomeasure::estimators::KsgType;
use infomeasure::estimators::approaches::MinkowskiP;
use infomeasure::estimators::approaches::expfam::kozachenko_leonenko::KozachenkoLeonenkoEntropy;
use infomeasure::estimators::approaches::expfam::renyi::RenyiEntropy;
use infomeasure::estimators::approaches::expfam::tsallis::TsallisEntropy;
use infomeasure::estimators::approaches::expfam::{
    ExpfamError, KlConfig, MAX_DIMENSION, NoiseConfig, OutputRequest, RenyiConfig, TsallisConfig,
    WorkerPolicy, kl_cross_entropy, kl_entropy, renyi_cross_entropy, renyi_entropy,
    tsallis_cross_entropy, tsallis_entropy,
};
use infomeasure::estimators::traits::{CrossEntropy, GlobalValue, LocalValues};
use ndarray::{Array1, Array2, ArrayView2, array, s};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand_distr::{Distribution, Normal};

const METRICS: [f64; 5] = [1.0, 1.5, 2.0, 3.0, f64::INFINITY];

fn cpu() -> WorkerPolicy {
    WorkerPolicy::Default
}

fn lcg_matrix(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
    let mut state = seed | 1;
    Array2::from_shape_fn((rows, cols), |_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    })
}

fn assert_close(got: f64, want: f64, context: &str) {
    if want.is_nan() || got.is_nan() {
        assert!(
            want.is_nan() && got.is_nan(),
            "{context}: got {got}, want {want}"
        );
    } else if want.is_infinite() || got.is_infinite() {
        assert_eq!(got, want, "{context}: got {got}, want {want}");
    } else {
        let tolerance = 1e-11 * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "{context}: got {got}, want {want} (diff {})",
            (got - want).abs()
        );
    }
}

fn assert_locals_close(got: &Array1<f64>, want: &[f64], context: &str) {
    assert_eq!(got.len(), want.len(), "{context}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_close(*g, *w, &format!("{context}[{i}]"));
    }
}

fn assert_global_close(got: f64, want: f64, context: &str) {
    assert_close(got, want, context);
    if !want.is_nan() && !want.is_infinite() {
        let tolerance = 1e-10 * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "{context}: got {got}, want {want}"
        );
    }
}

macro_rules! dispatch_const {
    ($k:expr, $func:ident $(, $arg:expr)*) => {
        match $k {
            1 => $func::<1>($($arg),*),
            2 => $func::<2>($($arg),*),
            3 => $func::<3>($($arg),*),
            4 => $func::<4>($($arg),*),
            5 => $func::<5>($($arg),*),
            6 => $func::<6>($($arg),*),
            7 => $func::<7>($($arg),*),
            8 => $func::<8>($($arg),*),
            9 => $func::<9>($($arg),*),
            10 => $func::<10>($($arg),*),
            11 => $func::<11>($($arg),*),
            12 => $func::<12>($($arg),*),
            13 => $func::<13>($($arg),*),
            14 => $func::<14>($($arg),*),
            15 => $func::<15>($($arg),*),
            16 => $func::<16>($($arg),*),
            17 => $func::<17>($($arg),*),
            18 => $func::<18>($($arg),*),
            19 => $func::<19>($($arg),*),
            20 => $func::<20>($($arg),*),
            21 => $func::<21>($($arg),*),
            22 => $func::<22>($($arg),*),
            23 => $func::<23>($($arg),*),
            24 => $func::<24>($($arg),*),
            25 => $func::<25>($($arg),*),
            26 => $func::<26>($($arg),*),
            27 => $func::<27>($($arg),*),
            28 => $func::<28>($($arg),*),
            29 => $func::<29>($($arg),*),
            30 => $func::<30>($($arg),*),
            31 => $func::<31>($($arg),*),
            32 => $func::<32>($($arg),*),
            d => panic!("test dimension {d} is outside 1..=32"),
        }
    };
}

fn const_kl(
    dim: usize,
    data: &Array2<f64>,
    k: usize,
    ksg_type: KsgType,
    metric: MinkowskiP,
    base: f64,
) -> (f64, Vec<f64>) {
    fn inner<const K: usize>(
        data: &Array2<f64>,
        k: usize,
        ksg_type: KsgType,
        metric: MinkowskiP,
        base: f64,
    ) -> (f64, Vec<f64>) {
        let est = KozachenkoLeonenkoEntropy::<K>::new(data.clone(), k, 0.0)
            .with_type(ksg_type)
            .with_metric(metric)
            .with_base(base);
        (est.global_value(), est.local_values().to_vec())
    }
    dispatch_const!(dim, inner, data, k, ksg_type, metric, base)
}

fn const_kl_cross(
    dim: usize,
    p: &Array2<f64>,
    q: &Array2<f64>,
    k: usize,
    ksg_type: KsgType,
    metric: MinkowskiP,
    base: f64,
) -> f64 {
    fn inner<const K: usize>(
        p: &Array2<f64>,
        q: &Array2<f64>,
        k: usize,
        ksg_type: KsgType,
        metric: MinkowskiP,
        base: f64,
    ) -> f64 {
        let p_est = KozachenkoLeonenkoEntropy::<K>::new(p.clone(), k, 0.0)
            .with_type(ksg_type)
            .with_metric(metric)
            .with_base(base);
        let q_est = KozachenkoLeonenkoEntropy::<K>::new(q.clone(), k, 0.0)
            .with_type(ksg_type)
            .with_metric(metric)
            .with_base(base);
        p_est.cross_entropy(&q_est)
    }
    dispatch_const!(dim, inner, p, q, k, ksg_type, metric, base)
}

fn const_renyi(
    dim: usize,
    data: &Array2<f64>,
    k: usize,
    alpha: f64,
    metric: MinkowskiP,
    base: f64,
) -> f64 {
    fn inner<const K: usize>(
        data: &Array2<f64>,
        k: usize,
        alpha: f64,
        metric: MinkowskiP,
        base: f64,
    ) -> f64 {
        RenyiEntropy::<K>::new(data.clone(), k, alpha, 0.0)
            .with_metric(metric)
            .with_base(base)
            .global_value()
    }
    dispatch_const!(dim, inner, data, k, alpha, metric, base)
}

fn const_renyi_cross(
    dim: usize,
    p: &Array2<f64>,
    q: &Array2<f64>,
    k: usize,
    alpha: f64,
    metric: MinkowskiP,
    base: f64,
) -> f64 {
    fn inner<const K: usize>(
        p: &Array2<f64>,
        q: &Array2<f64>,
        k: usize,
        alpha: f64,
        metric: MinkowskiP,
        base: f64,
    ) -> f64 {
        let p_est = RenyiEntropy::<K>::new(p.clone(), k, alpha, 0.0)
            .with_metric(metric)
            .with_base(base);
        let q_est = RenyiEntropy::<K>::new(q.clone(), k, alpha, 0.0)
            .with_metric(metric)
            .with_base(base);
        p_est.cross_entropy(&q_est)
    }
    dispatch_const!(dim, inner, p, q, k, alpha, metric, base)
}

fn const_tsallis(
    dim: usize,
    data: &Array2<f64>,
    k: usize,
    q: f64,
    metric: MinkowskiP,
    base: f64,
) -> f64 {
    fn inner<const K: usize>(
        data: &Array2<f64>,
        k: usize,
        q: f64,
        metric: MinkowskiP,
        base: f64,
    ) -> f64 {
        TsallisEntropy::<K>::new(data.clone(), k, q, 0.0)
            .with_metric(metric)
            .with_base(base)
            .global_value()
    }
    dispatch_const!(dim, inner, data, k, q, metric, base)
}

fn const_tsallis_cross(
    dim: usize,
    p: &Array2<f64>,
    q: &Array2<f64>,
    k: usize,
    q_value: f64,
    metric: MinkowskiP,
    base: f64,
) -> f64 {
    fn inner<const K: usize>(
        p: &Array2<f64>,
        q: &Array2<f64>,
        k: usize,
        q_value: f64,
        metric: MinkowskiP,
        base: f64,
    ) -> f64 {
        let p_est = TsallisEntropy::<K>::new(p.clone(), k, q_value, 0.0)
            .with_metric(metric)
            .with_base(base);
        let q_est = TsallisEntropy::<K>::new(q.clone(), k, q_value, 0.0)
            .with_metric(metric)
            .with_base(base);
        p_est.cross_entropy(&q_est)
    }
    dispatch_const!(dim, inner, p, q, k, q_value, metric, base)
}

// ---------------------------------------------------------------------------
// Config, parameter and input validation
// ---------------------------------------------------------------------------

#[test]
fn runtime_config_validation_is_structured_without_panics() {
    assert_eq!(
        KlConfig::new(1).unwrap().metric,
        MinkowskiP::INF,
        "KL defaults to Chebyshev"
    );
    assert_eq!(RenyiConfig::new(1, 0.5).unwrap().metric, MinkowskiP::TWO);
    assert_eq!(TsallisConfig::new(1, 0.5).unwrap().metric, MinkowskiP::TWO);

    assert!(matches!(
        KlConfig::new(0),
        Err(ExpfamError::InvalidK { k: 0 })
    ));
    for alpha in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            RenyiConfig::new(2, alpha).is_err(),
            "alpha={alpha} should be rejected"
        );
    }
    for q in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            TsallisConfig::new(2, q).is_err(),
            "q={q} should be rejected"
        );
    }

    for base in [0.0, -1.0, 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let kl = KlConfig::new(2).unwrap();
        assert!(matches!(
            kl.clone().with_base(base),
            Err(ExpfamError::InvalidBase { .. })
        ));
        let renyi = RenyiConfig::new(2, 0.5).unwrap();
        assert!(matches!(
            renyi.with_base(base),
            Err(ExpfamError::InvalidBase { .. })
        ));
        // Tsallis q == 1 is the Shannon branch and validates base.
        let tsallis_shannon = TsallisConfig::new(2, 1.0).unwrap();
        assert!(matches!(
            tsallis_shannon.with_base(base),
            Err(ExpfamError::InvalidBase { .. })
        ));
        // Tsallis q != 1 ignores base completely, including invalid values.
        let tsallis_general = TsallisConfig::new(2, 0.5).unwrap();
        assert!(
            tsallis_general.with_base(base).is_ok(),
            "Tsallis q != 1 must not validate base={base}"
        );
    }

    assert_eq!(NoiseConfig::none(), NoiseConfig::default());
    assert_eq!(RenyiConfig::new(2, 0.5).unwrap().noise, NoiseConfig::none());
    assert_eq!(
        TsallisConfig::new(2, 0.5).unwrap().noise,
        NoiseConfig::none()
    );
    for level in [-1e-3, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            NoiseConfig::new(level, Some(1)),
            Err(ExpfamError::InvalidNoise { .. })
        ));
        assert!(matches!(
            KlConfig::new(2).unwrap().with_noise(level, None),
            Err(ExpfamError::InvalidNoise { .. })
        ));
        assert!(matches!(
            RenyiConfig::new(2, 0.5).unwrap().with_noise(level, None),
            Err(ExpfamError::InvalidNoise { .. })
        ));
        assert!(matches!(
            TsallisConfig::new(2, 0.5).unwrap().with_noise(level, None),
            Err(ExpfamError::InvalidNoise { .. })
        ));
        assert!(matches!(
            TsallisConfig::new(2, 1.0)
                .unwrap()
                .with_noise(level, Some(9)),
            Err(ExpfamError::InvalidNoise { .. })
        ));
    }
    assert!(NoiseConfig::new(0.0, None).is_ok());
    assert!(NoiseConfig::new(-0.0, Some(7)).unwrap().validate().is_ok());
    assert_eq!(NoiseConfig::seeded(0.1, 42).unwrap().seed, Some(42));
    let custom_noise = NoiseConfig::seeded(0.02, 13).unwrap();
    assert_eq!(
        RenyiConfig::new(2, 0.5)
            .unwrap()
            .with_noise_config(custom_noise)
            .unwrap()
            .noise,
        custom_noise
    );
    assert_eq!(
        TsallisConfig::new(2, 0.5)
            .unwrap()
            .with_noise_config(custom_noise)
            .unwrap()
            .noise,
        custom_noise
    );
    let mut bad_noise_renyi = RenyiConfig::new(2, 0.5).unwrap();
    bad_noise_renyi.noise.level = -0.5;
    assert!(matches!(
        bad_noise_renyi.validate(),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    let mut bad_noise_tsallis = TsallisConfig::new(2, 0.5).unwrap();
    bad_noise_tsallis.noise.level = f64::NAN;
    assert!(matches!(
        bad_noise_tsallis.validate(),
        Err(ExpfamError::InvalidNoise { .. })
    ));

    for p in [f64::NAN, 0.0, 0.5, 0.999, -1.0, f64::NEG_INFINITY] {
        assert!(matches!(
            KlConfig::new(2).unwrap().with_minkowski_p(p),
            Err(ExpfamError::InvalidMetric { .. })
        ));
        assert!(matches!(
            RenyiConfig::new(2, 0.5).unwrap().with_minkowski_p(p),
            Err(ExpfamError::InvalidMetric { .. })
        ));
        assert!(matches!(
            TsallisConfig::new(2, 0.5).unwrap().with_minkowski_p(p),
            Err(ExpfamError::InvalidMetric { .. })
        ));
    }
    // Mutating a public field is caught again at entry validation.
    let mut mutated = KlConfig::new(2).unwrap();
    mutated.base = 1.0;
    assert!(matches!(
        mutated.validate(),
        Err(ExpfamError::InvalidBase { .. })
    ));
    let mut mutated_q = TsallisConfig::new(2, 0.5).unwrap();
    mutated_q.base = f64::NAN;
    assert!(mutated_q.validate().is_ok());
    mutated_q.q = 1.0;
    assert!(mutated_q.validate().is_err());

    assert_eq!(
        WorkerPolicy::from_requested(None).unwrap(),
        WorkerPolicy::Default
    );
    assert_eq!(
        WorkerPolicy::from_requested(Some(1)).unwrap(),
        WorkerPolicy::Serial
    );
    assert_eq!(
        WorkerPolicy::from_requested(Some(4)).unwrap(),
        WorkerPolicy::Threads(4)
    );
    assert!(matches!(
        WorkerPolicy::from_requested(Some(0)),
        Err(ExpfamError::InvalidWorkers { workers: 0 })
    ));
    assert!(matches!(
        WorkerPolicy::Threads(0).validate(),
        Err(ExpfamError::InvalidWorkers { workers: 0 })
    ));
}

#[test]
fn runtime_input_validation_returns_structured_errors() {
    let data = lcg_matrix(12, 2, 11);
    let kl = KlConfig::new(2).unwrap();
    let global = OutputRequest::GlobalOnly;
    let local = OutputRequest::LocalAndGlobal;

    // Empty variables / blocks / rows.
    assert!(matches!(
        kl_entropy(&[], &kl, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 1,
            actual: 0
        })
    ));
    let empty_rows = Array2::<f64>::zeros((0, 2));
    let empty_cols = Array2::<f64>::zeros((12, 0));
    assert!(matches!(
        kl_entropy(&[empty_rows.view()], &kl, global, cpu()),
        Err(ExpfamError::EmptyData)
    ));
    assert!(matches!(
        kl_entropy(&[empty_cols.view()], &kl, global, cpu()),
        Err(ExpfamError::EmptyColumns { block: 0 })
    ));
    assert!(matches!(
        kl_entropy(&[data.view(), empty_cols.view()], &kl, global, cpu()),
        Err(ExpfamError::EmptyColumns { block: 1 })
    ));

    // Row mismatches, including an empty subsequent block.
    let shorter = lcg_matrix(10, 1, 13);
    assert!(matches!(
        kl_entropy(&[data.view(), shorter.view()], &kl, global, cpu()),
        Err(ExpfamError::RowCountMismatch {
            expected: 12,
            actual: 10
        })
    ));
    assert!(matches!(
        kl_entropy(
            &[data.view(), Array2::<f64>::zeros((0, 1)).view()],
            &kl,
            global,
            cpu()
        ),
        Err(ExpfamError::RowCountMismatch {
            expected: 12,
            actual: 0
        })
    ));

    // Non-finite input reports row and block-group column offset.
    let mut bad = data.clone();
    bad[[4, 1]] = f64::NAN;
    assert!(matches!(
        kl_entropy(&[data.view(), bad.view()], &kl, global, cpu()),
        Err(ExpfamError::NonFiniteInput { row: 4, column: 3 })
    ));
    let mut bad_query = data.clone();
    bad_query[[3, 0]] = f64::INFINITY;
    assert!(matches!(
        kl_cross_entropy(&[bad_query.view()], &[data.view()], &kl, cpu()),
        Err(ExpfamError::NonFiniteInput { row: 3, column: 0 })
    ));

    // Dimensions 1..=32 are accepted, 33 is a structured error, including
    // across multiple blocks whose combined column count exceeds the cap.
    let wide = lcg_matrix(16, MAX_DIMENSION + 1, 17);
    assert!(matches!(
        kl_entropy(&[wide.view()], &kl, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert_eq!(wide.ncols(), MAX_DIMENSION + 1);
    let wide_a = lcg_matrix(16, 16, 19);
    let wide_b = lcg_matrix(16, 17, 23);
    assert!(matches!(
        kl_entropy(&[wide_a.view(), wide_b.view()], &kl, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        renyi_cross_entropy(
            &[wide_a.view(), wide_b.view()],
            &[wide_a.view(), wide_b.view()],
            &RenyiConfig::new(2, 0.5).unwrap(),
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        tsallis_entropy(
            &[wide_a.view(), wide_b.view()],
            &TsallisConfig::new(2, 0.5).unwrap(),
            global,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));

    // k bounds: zero is a config error; self queries need k < N.
    assert!(matches!(
        KlConfig::new(0),
        Err(ExpfamError::InvalidK { k: 0 })
    ));
    let one = array![[1.0]];
    assert!(matches!(
        kl_entropy(&[one.view()], &kl, global, cpu()),
        Err(ExpfamError::InsufficientSelfSamples { k: 2, n_samples: 1 })
    ));
    assert!(matches!(
        renyi_entropy(
            &[one.view()],
            &RenyiConfig::new(1, 0.5).unwrap(),
            global,
            cpu()
        ),
        Err(ExpfamError::InsufficientSelfSamples { k: 1, n_samples: 1 })
    ));
    assert!(matches!(
        tsallis_entropy(
            &[one.view()],
            &TsallisConfig::new(1, 0.5).unwrap(),
            global,
            cpu()
        ),
        Err(ExpfamError::InsufficientSelfSamples { k: 1, n_samples: 1 })
    ));

    // Cross row counts may differ, but total columns must match.
    let p_small = lcg_matrix(4, 2, 19);
    let q_large = lcg_matrix(8, 2, 23);
    let mismatch = lcg_matrix(4, 1, 29);
    assert!(matches!(
        kl_cross_entropy(&[mismatch.view()], &[q_large.view()], &kl, cpu()),
        Err(ExpfamError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));
    // k may exceed len(P) as long as k <= len(Q).
    let cross = kl_cross_entropy(&[p_small.view()], &[q_large.view()], &kl, cpu()).unwrap();
    assert!(cross.local.is_none());
    // k > len(Q) is a structured error for every family.
    let kl6 = KlConfig::new(6).unwrap();
    assert!(matches!(
        kl_cross_entropy(&[p_small.view()], &[q_small_ref().view()], &kl6, cpu()),
        Err(ExpfamError::InsufficientReferenceSamples { k: 6, n_samples: 4 })
    ));
    assert!(matches!(
        renyi_cross_entropy(
            &[p_small.view()],
            &[q_small_ref().view()],
            &RenyiConfig::new(6, 0.5).unwrap(),
            cpu()
        ),
        Err(ExpfamError::InsufficientReferenceSamples { k: 6, n_samples: 4 })
    ));
    assert!(matches!(
        tsallis_cross_entropy(
            &[p_small.view()],
            &[q_small_ref().view()],
            &TsallisConfig::new(6, 0.5).unwrap(),
            cpu()
        ),
        Err(ExpfamError::InsufficientReferenceSamples { k: 6, n_samples: 4 })
    ));

    // Invalid workers are rejected before doing work.
    assert!(matches!(
        kl_entropy(&[data.view()], &kl, global, WorkerPolicy::Threads(0)),
        Err(ExpfamError::InvalidWorkers { workers: 0 })
    ));

    // Local values are unavailable for Rényi/Tsallis.
    assert!(matches!(
        renyi_entropy(
            &[data.view()],
            &RenyiConfig::new(2, 0.5).unwrap(),
            local,
            cpu()
        ),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));
    assert!(matches!(
        tsallis_entropy(
            &[data.view()],
            &TsallisConfig::new(2, 0.5).unwrap(),
            local,
            cpu()
        ),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));

    // Invalid noise on an entry is rejected (constructor would too).
    let mut noisy = KlConfig::new(2).unwrap();
    noisy.noise.level = -0.5;
    assert!(matches!(
        kl_entropy(&[data.view()], &noisy, global, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));
}

fn q_small_ref() -> Array2<f64> {
    lcg_matrix(4, 2, 127)
}

// ---------------------------------------------------------------------------
// Python parity fixtures and core estimator parity
// ---------------------------------------------------------------------------

#[test]
fn kl_matches_python_parity_fixtures() {
    // Duplicate/zero-distance global + local.
    let duplicates = array![[1.0], [1.0], [1.0], [2.0], [2.0]];
    let mut kl = KlConfig::new(2).unwrap().with_minkowski_p(2.0).unwrap();
    let res = kl_entropy(
        &[duplicates.view()],
        &kl,
        OutputRequest::LocalAndGlobal,
        cpu(),
    )
    .unwrap();
    assert_abs_diff_eq!(res.global, 0.7105922055573114, epsilon = 1e-10);
    assert_locals_close(
        res.local.as_ref().unwrap(),
        &[0.0, 0.0, 0.0, 1.7764805138932784, 1.7764805138932784],
        "KL duplicate local",
    );
    let local = res.local.as_ref().unwrap();
    assert_close(local.mean().unwrap(), res.global, "KL local mean");

    // Constant data maps zero-distance local terms to zero.
    let constant = Array2::from_elem((5, 1), 1.0);
    let res = kl_entropy(
        &[constant.view()],
        &kl,
        OutputRequest::LocalAndGlobal,
        cpu(),
    )
    .unwrap();
    assert_eq!(res.global, 0.0);
    assert_eq!(res.local.as_ref().unwrap().to_vec(), vec![0.0; 5]);

    // Type2/base scaling parity.
    let boundary = array![[0.0], [1.0], [3.0], [6.0], [10.0], [15.0]];
    for (base, expected) in [(2.0, 4.7950883187695), (10.0, 1.4434654158075897)] {
        kl = KlConfig::new(2)
            .unwrap()
            .with_minkowski_p(2.0)
            .unwrap()
            .with_base(base)
            .unwrap();
        let res = kl_entropy(
            &[boundary.view()],
            &kl,
            OutputRequest::LocalAndGlobal,
            cpu(),
        )
        .unwrap();
        assert_close(res.global, expected, "KL global base scaling");
        assert_close(
            res.local.as_ref().unwrap().mean().unwrap(),
            expected,
            "KL local mean",
        );
    }
    kl = KlConfig::new(2)
        .unwrap()
        .with_type(KsgType::Type2)
        .with_minkowski_p(2.0)
        .unwrap();
    let res = kl_entropy(
        &[duplicates.view()],
        &kl,
        OutputRequest::LocalAndGlobal,
        cpu(),
    )
    .unwrap();
    assert_close(res.global, 0.9105922055573114, "KL Type2 global");

    // Unequal cross-entropy fixture (P=4 rows, Q=8 rows, k=6 > len(P)).
    let (p, q) = unequal_short_query();
    let kl6 = KlConfig::new(6).unwrap().with_minkowski_p(2.0).unwrap();
    let cross = kl_cross_entropy(&[p.view()], &[q.view()], &kl6, cpu()).unwrap();
    assert_close(cross.global, 2.311756080564772, "KL cross unequal");
    let kl6_base2 = kl6.clone().with_base(2.0).unwrap();
    let cross = kl_cross_entropy(&[p.view()], &[q.view()], &kl6_base2, cpu()).unwrap();
    assert_close(cross.global, 3.335159033175704, "KL cross base2");
}

fn unequal_short_query() -> (Array2<f64>, Array2<f64>) {
    let p = Array1::from(vec![0.0, 1.0, 2.0, 3.0])
        .into_shape_with_order((4, 1))
        .unwrap();
    let q = Array1::from(vec![0.1, 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1])
        .into_shape_with_order((8, 1))
        .unwrap();
    (p, q)
}

#[test]
fn renyi_and_tsallis_match_python_parity_fixtures() {
    let duplicates = array![[1.0], [1.0], [1.0], [2.0], [2.0]];
    let constant = Array2::from_elem((5, 1), 1.0);
    let global = OutputRequest::GlobalOnly;

    for (k, alpha, expected) in [
        (1usize, 1.0, 0.0),
        (2, 1.0, 0.6626628826325475),
        (3, 1.0, 1.156657206581369),
        (2, 0.5, -0.3225056630143124),
        (2, 2.0, 2.995732273553991),
    ] {
        let cfg = RenyiConfig::new(k, alpha).unwrap();
        let res = renyi_entropy(&[duplicates.view()], &cfg, global, cpu()).unwrap();
        assert_close(
            res.global,
            expected,
            &format!("Renyi duplicate k={k} alpha={alpha}"),
        );
        // Constant radii yield zero for every branch tested here except the
        // documented constant-alpha domain; compare against the const wrapper.
        let expected_const =
            const_renyi(1, &constant, k, alpha, MinkowskiP::TWO, std::f64::consts::E);
        let const_res = renyi_entropy(&[constant.view()], &cfg, global, cpu()).unwrap();
        assert_close(const_res.global, expected_const, "Renyi constant parity");
    }

    for (k, q, expected) in [
        (1usize, 1.0, 0.0),
        (2, 1.0, 0.6626628826325475),
        (3, 1.0, 1.156657206581369),
        (2, 0.5, -0.29784627028722044),
        (2, 2.0, 0.95),
    ] {
        let cfg = TsallisConfig::new(k, q).unwrap();
        let res = tsallis_entropy(&[duplicates.view()], &cfg, global, cpu()).unwrap();
        assert_close(
            res.global,
            expected,
            &format!("Tsallis duplicate k={k} q={q}"),
        );
        let expected_const =
            const_tsallis(1, &constant, k, q, MinkowskiP::TWO, std::f64::consts::E);
        let const_res = tsallis_entropy(&[constant.view()], &cfg, global, cpu()).unwrap();
        assert_close(const_res.global, expected_const, "Tsallis constant parity");
    }

    // Unequal cross fixtures (P=4, Q=8, k=2).
    let (p, q_data) = unequal_short_query();
    for (alpha, expected) in [
        (1.0, 2.2946115453490257),
        (0.5, 2.149949083558469),
        (2.0, 2.713748222216848),
    ] {
        let cfg = RenyiConfig::new(2, alpha).unwrap();
        let res = renyi_cross_entropy(&[p.view()], &[q_data.view()], &cfg, cpu()).unwrap();
        assert_close(res.global, expected, &format!("Renyi cross alpha={alpha}"));
    }
    for (q_value, expected) in [
        (1.0, 2.2946115453490257),
        (0.5, 3.85983661815417),
        (2.0, 0.9337121212121212),
    ] {
        let cfg = TsallisConfig::new(2, q_value).unwrap();
        let res = tsallis_cross_entropy(&[p.view()], &[q_data.view()], &cfg, cpu()).unwrap();
        assert_close(res.global, expected, &format!("Tsallis cross q={q_value}"));
    }

    // Exact branch boundaries and base scaling match Python fixtures.
    let boundary = array![[0.0], [1.0], [3.0], [6.0], [10.0], [15.0]];
    for (alpha, expected) in [(1.0, 3.227022192693308), (3.0, 0.0)] {
        let cfg = RenyiConfig::new(2, alpha).unwrap();
        let res = renyi_entropy(&[boundary.view()], &cfg, global, cpu()).unwrap();
        assert_close(
            res.global,
            expected,
            &format!("Renyi boundary alpha={alpha}"),
        );
    }
    for (q_value, expected) in [(1.0, 3.227022192693308), (3.0, 0.0)] {
        let cfg = TsallisConfig::new(2, q_value).unwrap();
        let res = tsallis_entropy(&[boundary.view()], &cfg, global, cpu()).unwrap();
        assert_close(
            res.global,
            expected,
            &format!("Tsallis boundary q={q_value}"),
        );
    }
    for (alpha, base2, base10) in [
        (1.0, 4.655608914237264, 1.4014779312660357),
        (0.5, 4.527880046181905, 1.363027710669166),
        (2.0, 5.117972921807591, 1.5406633664601121),
    ] {
        let cfg2 = RenyiConfig::new(2, alpha).unwrap().with_base(2.0).unwrap();
        let cfg10 = RenyiConfig::new(2, alpha).unwrap().with_base(10.0).unwrap();
        assert_close(
            renyi_entropy(&[boundary.view()], &cfg2, global, cpu())
                .unwrap()
                .global,
            base2,
            "Renyi base2",
        );
        assert_close(
            renyi_entropy(&[boundary.view()], &cfg10, global, cpu())
                .unwrap()
                .global,
            base10,
            "Renyi base10",
        );
    }
    for (q_value, base2, base10) in [
        (1.0, 4.655608914237264, 1.4014779312660357),
        (0.5, 7.606028061853056, 7.606028061853056),
        (2.0, 0.9712037037037037, 0.9712037037037037),
    ] {
        let cfg2 = TsallisConfig::new(2, q_value)
            .unwrap()
            .with_base(2.0)
            .unwrap();
        let cfg10 = TsallisConfig::new(2, q_value)
            .unwrap()
            .with_base(10.0)
            .unwrap();
        assert_close(
            tsallis_entropy(&[boundary.view()], &cfg2, global, cpu())
                .unwrap()
                .global,
            base2,
            "Tsallis base2",
        );
        assert_close(
            tsallis_entropy(&[boundary.view()], &cfg10, global, cpu())
                .unwrap()
                .global,
            base10,
            "Tsallis base10",
        );
    }

    // Tsallis q != 1 ignores base completely, including unsupported bases;
    // q == 1 scales with base.
    let natural_h = tsallis_entropy(
        &[boundary.view()],
        &TsallisConfig::new(2, 0.5).unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    for base in [0.0, -2.0, 1.0, 10.0, f64::NAN] {
        let cfg = TsallisConfig::new(2, 0.5).unwrap().with_base(base).unwrap();
        let value = tsallis_entropy(&[boundary.view()], &cfg, global, cpu())
            .unwrap()
            .global;
        assert_close(
            value,
            natural_h,
            &format!("Tsallis q!=1 ignores base={base}"),
        );
    }
    let mut cfg_bad = TsallisConfig::new(2, 0.5).unwrap();
    cfg_bad.base = 0.0;
    let cross_general = tsallis_cross_entropy(&[p.view()], &[q_data.view()], &cfg_bad, cpu())
        .unwrap()
        .global;
    let cross_natural = tsallis_cross_entropy(
        &[p.view()],
        &[q_data.view()],
        &TsallisConfig::new(2, 0.5).unwrap(),
        cpu(),
    )
    .unwrap()
    .global;
    assert_close(
        cross_general,
        cross_natural,
        "Tsallis q!=1 cross ignores base",
    );
}

#[test]
fn cross_unequal_rows_and_blocks_match_const_estimators() {
    let p = lcg_matrix(7, 3, 31);
    let q = lcg_matrix(13, 3, 37);
    let k = 4usize;

    // P shorter than Q, and P longer than Q.
    for (p_data, q_data) in [(&p, &q), (&q, &p)] {
        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            let cfg = KlConfig::new(k)
                .unwrap()
                .with_type(ksg_type)
                .with_minkowski_p(1.5)
                .unwrap()
                .with_base(2.0)
                .unwrap();
            let res = kl_cross_entropy(&[p_data.view()], &[q_data.view()], &cfg, cpu()).unwrap();
            let want = const_kl_cross(3, p_data, q_data, k, ksg_type, MinkowskiP::new(1.5), 2.0);
            assert_global_close(res.global, want, "KL cross unequal parity");
            assert!(res.local.is_none());
        }

        let cfg = RenyiConfig::new(k, 0.75)
            .unwrap()
            .with_minkowski_p(2.0)
            .unwrap();
        let res = renyi_cross_entropy(&[p_data.view()], &[q_data.view()], &cfg, cpu()).unwrap();
        let want = const_renyi_cross(
            3,
            p_data,
            q_data,
            k,
            0.75,
            MinkowskiP::TWO,
            std::f64::consts::E,
        );
        assert_global_close(res.global, want, "Renyi cross unequal parity");
        assert!(res.local.is_none());

        let cfg = TsallisConfig::new(k, 1.25).unwrap();
        let res = tsallis_cross_entropy(&[p_data.view()], &[q_data.view()], &cfg, cpu()).unwrap();
        let want = const_tsallis_cross(
            3,
            p_data,
            q_data,
            k,
            1.25,
            MinkowskiP::TWO,
            std::f64::consts::E,
        );
        assert_global_close(res.global, want, "Tsallis cross unequal parity");
        assert!(res.local.is_none());
    }

    // Cross with multiple column blocks on both sides.
    let p_a = lcg_matrix(6, 2, 41);
    let p_b = lcg_matrix(6, 1, 43);
    let q_a = lcg_matrix(9, 1, 47);
    let q_b = lcg_matrix(9, 2, 53);
    let cfg = KlConfig::new(3)
        .unwrap()
        .with_metric(MinkowskiP::ONE)
        .unwrap();
    let res = kl_cross_entropy(
        &[p_a.view(), p_b.view()],
        &[q_a.view(), q_b.view()],
        &cfg,
        cpu(),
    )
    .unwrap();
    let p_join = concat_columns(&[&p_a, &p_b]);
    let q_join = concat_columns(&[&q_a, &q_b]);
    let want = const_kl_cross(
        3,
        &p_join,
        &q_join,
        3,
        KsgType::Type1,
        MinkowskiP::ONE,
        std::f64::consts::E,
    );
    assert_global_close(res.global, want, "KL cross blocks parity");

    let renyi_cfg = RenyiConfig::new(3, 0.75).unwrap();
    let renyi_res = renyi_cross_entropy(
        &[p_a.view(), p_b.view()],
        &[q_a.view(), q_b.view()],
        &renyi_cfg,
        cpu(),
    )
    .unwrap();
    let renyi_want = const_renyi_cross(
        3,
        &p_join,
        &q_join,
        3,
        0.75,
        MinkowskiP::TWO,
        std::f64::consts::E,
    );
    assert_global_close(renyi_res.global, renyi_want, "Renyi cross blocks parity");

    let tsallis_cfg = TsallisConfig::new(3, 1.25).unwrap();
    let tsallis_res = tsallis_cross_entropy(
        &[p_a.view(), p_b.view()],
        &[q_a.view(), q_b.view()],
        &tsallis_cfg,
        cpu(),
    )
    .unwrap();
    let tsallis_want = const_tsallis_cross(
        3,
        &p_join,
        &q_join,
        3,
        1.25,
        MinkowskiP::TWO,
        std::f64::consts::E,
    );
    assert_global_close(
        tsallis_res.global,
        tsallis_want,
        "Tsallis cross blocks parity",
    );

    // Cross empty P or Q is a structured error.
    let empty = Array2::<f64>::zeros((0, 3));
    assert!(matches!(
        kl_cross_entropy(
            &[empty.view()],
            &[q.view()],
            &KlConfig::new(2).unwrap(),
            cpu()
        ),
        Err(ExpfamError::EmptyData)
    ));
    assert!(matches!(
        renyi_cross_entropy(
            &[p.view()],
            &[empty.view()],
            &RenyiConfig::new(2, 0.5).unwrap(),
            cpu()
        ),
        Err(ExpfamError::EmptyData)
    ));
    assert!(matches!(
        tsallis_cross_entropy(
            &[p.view()],
            &[empty.view()],
            &TsallisConfig::new(2, 0.5).unwrap(),
            cpu()
        ),
        Err(ExpfamError::EmptyData)
    ));
}

fn concat_columns(blocks: &[&Array2<f64>]) -> Array2<f64> {
    let rows = blocks[0].nrows();
    let cols: usize = blocks.iter().map(|b| b.ncols()).sum();
    let mut out = Array2::<f64>::zeros((rows, cols));
    let mut offset = 0;
    for block in blocks {
        for row in 0..rows {
            for col in 0..block.ncols() {
                out[[row, offset + col]] = block[[row, col]];
            }
        }
        offset += block.ncols();
    }
    out
}

// ---------------------------------------------------------------------------
// Dimensions, joint blocks, metrics
// ---------------------------------------------------------------------------

#[test]
fn runtime_handles_all_dimensions_1_through_32_and_rejects_33() {
    let rows = 20usize;
    let k = 3usize;
    for dim in 1..=MAX_DIMENSION {
        let data = lcg_matrix(rows, dim, 100 + dim as u64);
        let reference = lcg_matrix(rows + 4, dim, 500 + dim as u64);

        let kl_cfg = KlConfig::new(k).unwrap().with_minkowski_p(2.0).unwrap();
        let kl_res = kl_entropy(
            &[data.view()],
            &kl_cfg,
            OutputRequest::LocalAndGlobal,
            cpu(),
        )
        .unwrap();
        let (kl_global, kl_local) = const_kl(
            dim,
            &data,
            k,
            KsgType::Type1,
            MinkowskiP::TWO,
            std::f64::consts::E,
        );
        assert_close(kl_res.global, kl_global, &format!("KL dim={dim} global"));
        assert_locals_close(
            kl_res.local.as_ref().unwrap(),
            &kl_local,
            &format!("KL dim={dim} local"),
        );

        let kl_cross_res =
            kl_cross_entropy(&[data.view()], &[reference.view()], &kl_cfg, cpu()).unwrap();
        let kl_cross_want = const_kl_cross(
            dim,
            &data,
            &reference,
            k,
            KsgType::Type1,
            MinkowskiP::TWO,
            std::f64::consts::E,
        );
        assert_global_close(
            kl_cross_res.global,
            kl_cross_want,
            &format!("KL cross dim={dim}"),
        );

        let renyi_cfg = RenyiConfig::new(k, 0.75).unwrap();
        let renyi_res =
            renyi_entropy(&[data.view()], &renyi_cfg, OutputRequest::GlobalOnly, cpu()).unwrap();
        let renyi_want = const_renyi(dim, &data, k, 0.75, MinkowskiP::TWO, std::f64::consts::E);
        assert_global_close(renyi_res.global, renyi_want, &format!("Renyi dim={dim}"));
        let renyi_cross_res =
            renyi_cross_entropy(&[data.view()], &[reference.view()], &renyi_cfg, cpu()).unwrap();
        let renyi_cross_want = const_renyi_cross(
            dim,
            &data,
            &reference,
            k,
            0.75,
            MinkowskiP::TWO,
            std::f64::consts::E,
        );
        assert_global_close(
            renyi_cross_res.global,
            renyi_cross_want,
            &format!("Renyi cross dim={dim}"),
        );

        let tsallis_cfg = TsallisConfig::new(k, 1.25).unwrap();
        let tsallis_res = tsallis_entropy(
            &[data.view()],
            &tsallis_cfg,
            OutputRequest::GlobalOnly,
            cpu(),
        )
        .unwrap();
        let tsallis_want = const_tsallis(dim, &data, k, 1.25, MinkowskiP::TWO, std::f64::consts::E);
        assert_global_close(
            tsallis_res.global,
            tsallis_want,
            &format!("Tsallis dim={dim}"),
        );
        let tsallis_cross_res =
            tsallis_cross_entropy(&[data.view()], &[reference.view()], &tsallis_cfg, cpu())
                .unwrap();
        let tsallis_cross_want = const_tsallis_cross(
            dim,
            &data,
            &reference,
            k,
            1.25,
            MinkowskiP::TWO,
            std::f64::consts::E,
        );
        assert_global_close(
            tsallis_cross_res.global,
            tsallis_cross_want,
            &format!("Tsallis cross dim={dim}"),
        );
    }

    let too_wide = lcg_matrix(rows, MAX_DIMENSION + 1, 9);
    assert!(matches!(
        renyi_entropy(
            &[too_wide.view()],
            &RenyiConfig::new(2, 0.5).unwrap(),
            OutputRequest::GlobalOnly,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        tsallis_entropy(
            &[too_wide.view()],
            &TsallisConfig::new(2, 0.5).unwrap(),
            OutputRequest::GlobalOnly,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
}

#[test]
fn joint_entropy_accepts_arbitrary_column_blocks_and_strided_views() {
    let x = lcg_matrix(18, 2, 61);
    let y = lcg_matrix(18, 1, 67);
    let z = lcg_matrix(18, 3, 71);
    let w = lcg_matrix(18, 2, 73);
    let blocks = [&x, &y, &z, &w];
    let joined = concat_columns(&blocks);
    assert_eq!(joined.ncols(), 8);

    let kl_cfg = KlConfig::new(3).unwrap().with_minkowski_p(1.5).unwrap();
    let views: Vec<ArrayView2<'_, f64>> = blocks.iter().map(|b| b.view()).collect();
    let kl_res = kl_entropy(&views, &kl_cfg, OutputRequest::LocalAndGlobal, cpu()).unwrap();
    let (kl_want, kl_local) = const_kl(
        8,
        &joined,
        3,
        KsgType::Type1,
        MinkowskiP::new(1.5),
        std::f64::consts::E,
    );
    assert_global_close(kl_res.global, kl_want, "KL joint blocks");
    assert_locals_close(
        kl_res.local.as_ref().unwrap(),
        &kl_local,
        "KL joint blocks local",
    );

    let renyi_cfg = RenyiConfig::new(3, 0.5).unwrap();
    let renyi_res = renyi_entropy(&views, &renyi_cfg, OutputRequest::GlobalOnly, cpu()).unwrap();
    let renyi_want = const_renyi(8, &joined, 3, 0.5, MinkowskiP::TWO, std::f64::consts::E);
    assert_global_close(renyi_res.global, renyi_want, "Renyi joint blocks");

    let tsallis_cfg = TsallisConfig::new(3, 0.8).unwrap();
    let tsallis_res =
        tsallis_entropy(&views, &tsallis_cfg, OutputRequest::GlobalOnly, cpu()).unwrap();
    let tsallis_want = const_tsallis(8, &joined, 3, 0.8, MinkowskiP::TWO, std::f64::consts::E);
    assert_global_close(tsallis_res.global, tsallis_want, "Tsallis joint blocks");
    assert!(renyi_res.local.is_none());
    assert!(tsallis_res.local.is_none());

    // Arbitrary variable count: 32 one-column blocks reach the dimension cap.
    let columns: Vec<Array2<f64>> = (0..MAX_DIMENSION)
        .map(|col| lcg_matrix(16, 1, 900 + col as u64))
        .collect();
    let column_views = columns.iter().map(|c| c.view()).collect::<Vec<_>>();
    let block_res = kl_entropy(
        &column_views,
        &KlConfig::new(2).unwrap().with_minkowski_p(2.0).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    let column_refs: Vec<&Array2<f64>> = columns.iter().collect();
    let wide_joined = concat_columns(&column_refs);
    let (wide_want, _) = const_kl(
        MAX_DIMENSION,
        &wide_joined,
        2,
        KsgType::Type1,
        MinkowskiP::TWO,
        std::f64::consts::E,
    );
    assert_global_close(block_res.global, wide_want, "32 one-column blocks");

    // Strided / column-sliced views work through the borrowed column plan.
    let sliced = joined.slice(s![.., ..;2]);
    let materialized = sliced.to_owned();
    let sliced_res = kl_entropy(&[sliced], &kl_cfg, OutputRequest::LocalAndGlobal, cpu()).unwrap();
    let direct_res = kl_entropy(
        &[materialized.view()],
        &kl_cfg,
        OutputRequest::LocalAndGlobal,
        cpu(),
    )
    .unwrap();
    assert_eq!(sliced_res.global.to_bits(), direct_res.global.to_bits());
    assert_eq!(sliced_res.local, direct_res.local);
}

#[test]
fn metrics_and_defaults_match_const_estimators() {
    let data = lcg_matrix(24, 3, 81);
    let reference = lcg_matrix(28, 3, 83);
    let k = 3usize;

    for p in METRICS {
        let metric = MinkowskiP::try_new(p).unwrap();

        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            let cfg = KlConfig::new(k)
                .unwrap()
                .with_type(ksg_type)
                .with_metric(metric)
                .unwrap();
            let res =
                kl_entropy(&[data.view()], &cfg, OutputRequest::LocalAndGlobal, cpu()).unwrap();
            let (want, want_local) = const_kl(3, &data, k, ksg_type, metric, std::f64::consts::E);
            assert_close(
                res.global,
                want,
                &format!("KL p={p} type={ksg_type:?} global"),
            );
            assert_locals_close(
                res.local.as_ref().unwrap(),
                &want_local,
                &format!("KL p={p} type={ksg_type:?} local"),
            );
            let cross = kl_cross_entropy(&[data.view()], &[reference.view()], &cfg, cpu()).unwrap();
            let want_cross = const_kl_cross(
                3,
                &data,
                &reference,
                k,
                ksg_type,
                metric,
                std::f64::consts::E,
            );
            assert_close(
                cross.global,
                want_cross,
                &format!("KL cross p={p} type={ksg_type:?}"),
            );
        }

        for (alpha, base) in [(0.5, 2.0), (1.0, std::f64::consts::E), (1.5, 10.0)] {
            let cfg = RenyiConfig::new(k, alpha)
                .unwrap()
                .with_metric(metric)
                .unwrap()
                .with_base(base)
                .unwrap();
            let res =
                renyi_entropy(&[data.view()], &cfg, OutputRequest::GlobalOnly, cpu()).unwrap();
            let want = const_renyi(3, &data, k, alpha, metric, base);
            assert_close(res.global, want, &format!("Renyi p={p} alpha={alpha}"));
            let cross =
                renyi_cross_entropy(&[data.view()], &[reference.view()], &cfg, cpu()).unwrap();
            let want_cross = const_renyi_cross(3, &data, &reference, k, alpha, metric, base);
            assert_close(
                cross.global,
                want_cross,
                &format!("Renyi cross p={p} alpha={alpha}"),
            );
        }

        for (q_value, base) in [(0.5, 2.0), (1.0, std::f64::consts::E), (1.5, 10.0)] {
            let cfg = TsallisConfig::new(k, q_value)
                .unwrap()
                .with_metric(metric)
                .unwrap()
                .with_base(base)
                .unwrap();
            let res =
                tsallis_entropy(&[data.view()], &cfg, OutputRequest::GlobalOnly, cpu()).unwrap();
            let want = const_tsallis(3, &data, k, q_value, metric, base);
            assert_close(res.global, want, &format!("Tsallis p={p} q={q_value}"));
            let cross =
                tsallis_cross_entropy(&[data.view()], &[reference.view()], &cfg, cpu()).unwrap();
            let want_cross = const_tsallis_cross(3, &data, &reference, k, q_value, metric, base);
            assert_close(
                cross.global,
                want_cross,
                &format!("Tsallis cross p={p} q={q_value}"),
            );
        }
    }

    // Default metrics and base behavior match the const estimators.
    let kl_default = kl_entropy(
        &[data.view()],
        &KlConfig::new(k).unwrap(),
        OutputRequest::LocalAndGlobal,
        cpu(),
    )
    .unwrap();
    let (kl_inf, kl_inf_local) = const_kl(
        3,
        &data,
        k,
        KsgType::Type1,
        MinkowskiP::INF,
        std::f64::consts::E,
    );
    assert_close(kl_default.global, kl_inf, "KL default metric");
    assert_locals_close(
        kl_default.local.as_ref().unwrap(),
        &kl_inf_local,
        "KL default metric local",
    );
    let renyi_default = renyi_entropy(
        &[data.view()],
        &RenyiConfig::new(k, 0.5).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    let renyi_two = const_renyi(3, &data, k, 0.5, MinkowskiP::TWO, std::f64::consts::E);
    assert_close(renyi_default.global, renyi_two, "Renyi default metric");
    let tsallis_default = tsallis_entropy(
        &[data.view()],
        &TsallisConfig::new(k, 0.5).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    let tsallis_two = const_tsallis(3, &data, k, 0.5, MinkowskiP::TWO, std::f64::consts::E);
    assert_close(
        tsallis_default.global,
        tsallis_two,
        "Tsallis default metric",
    );
}

// ---------------------------------------------------------------------------
// Noise policy
// ---------------------------------------------------------------------------

#[test]
fn kl_noise_zero_and_seeded_native_noise_are_deterministic() {
    let data = lcg_matrix(40, 2, 91);
    let reference = lcg_matrix(50, 2, 97);
    let output = OutputRequest::LocalAndGlobal;

    // Zero noise: seed is irrelevant and output is bitwise the const estimator.
    let zero = KlConfig::new(3)
        .unwrap()
        .with_minkowski_p(2.0)
        .unwrap()
        .with_noise(0.0, Some(12345))
        .unwrap();
    let zero_res = kl_entropy(&[data.view()], &zero, output, cpu()).unwrap();
    let (want, want_local) = const_kl(
        2,
        &data,
        3,
        KsgType::Type1,
        MinkowskiP::TWO,
        std::f64::consts::E,
    );
    assert_eq!(zero_res.global.to_bits(), want.to_bits());
    assert_eq!(
        zero_res
            .local
            .as_ref()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        want_local.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let no_seed = zero.clone().with_noise(0.0, None).unwrap();
    let no_seed_res = kl_entropy(&[data.view()], &no_seed, output, cpu()).unwrap();
    assert_eq!(zero_res, no_seed_res);

    // Positive noise with the same seed is bitwise reproducible.
    let seeded = KlConfig::new(3)
        .unwrap()
        .with_minkowski_p(2.0)
        .unwrap()
        .with_noise(0.01, Some(42))
        .unwrap();
    let first = kl_entropy(&[data.view()], &seeded, output, cpu()).unwrap();
    let second = kl_entropy(&[data.view()], &seeded, output, cpu()).unwrap();
    assert_eq!(first, second, "same seed must reproduce bitwise");
    assert_ne!(
        first.global.to_bits(),
        zero_res.global.to_bits(),
        "positive noise must change the estimate"
    );

    // A different seed gives a different realization.
    let other_seed = seeded.clone().with_noise(0.01, Some(43)).unwrap();
    let other = kl_entropy(&[data.view()], &other_seed, output, cpu()).unwrap();
    assert_ne!(other.global.to_bits(), first.global.to_bits());

    // Unseeded native noise still yields a finite deterministic-API result.
    let unseeded = seeded.clone().with_noise(0.01, None).unwrap();
    let unseeded_res = kl_entropy(&[data.view()], &unseeded, output, cpu()).unwrap();
    assert!(unseeded_res.global.is_finite());
    assert_eq!(unseeded_res.local.as_ref().unwrap().len(), data.nrows());

    // Cross-entropy uses one native noise stage for P and Q: deterministic
    // with a seed, distinct realizations for different seeds.
    let cross_first =
        kl_cross_entropy(&[data.view()], &[reference.view()], &seeded, cpu()).unwrap();
    let cross_second =
        kl_cross_entropy(&[data.view()], &[reference.view()], &seeded, cpu()).unwrap();
    assert_eq!(cross_first.global.to_bits(), cross_second.global.to_bits());
    let cross_other =
        kl_cross_entropy(&[data.view()], &[reference.view()], &other_seed, cpu()).unwrap();
    assert_ne!(cross_other.global.to_bits(), cross_first.global.to_bits());
    let cross_zero = kl_cross_entropy(&[data.view()], &[reference.view()], &zero, cpu()).unwrap();
    assert_ne!(cross_first.global.to_bits(), cross_zero.global.to_bits());

    // Invalid noise is rejected before neighbor search.
    for level in [-0.1, f64::NAN, f64::INFINITY] {
        let mut bad = seeded.clone();
        bad.noise.level = level;
        assert!(matches!(
            kl_entropy(&[data.view()], &bad, output, cpu()),
            Err(ExpfamError::InvalidNoise { .. })
        ));
        assert!(matches!(
            kl_cross_entropy(&[data.view()], &[reference.view()], &bad, cpu()),
            Err(ExpfamError::InvalidNoise { .. })
        ));
    }

    // Joint entropy with multiple blocks is deterministic under one seed.
    let block_a = lcg_matrix(30, 1, 101);
    let block_b = lcg_matrix(30, 1, 103);
    let joint_seeded = KlConfig::new(3)
        .unwrap()
        .with_minkowski_p(2.0)
        .unwrap()
        .with_noise(0.02, Some(7))
        .unwrap();
    let joint_a = kl_entropy(
        &[block_a.view(), block_b.view()],
        &joint_seeded,
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    let joint_b = kl_entropy(
        &[block_a.view(), block_b.view()],
        &joint_seeded,
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_eq!(joint_a.global.to_bits(), joint_b.global.to_bits());
}

#[test]
fn kl_noise_multi_block_order_matches_explicit_pre_noise_and_rejects_overflow() {
    let block_a = lcg_matrix(25, 1, 211);
    let block_b = lcg_matrix(25, 2, 223);
    let level = 0.03;
    let seed = 2026;

    // Native noise is applied once per input block/row/column before plans
    // concatenate blocks. An explicit pre-noised input with core noise 0 must
    // match bit-for-bit (the Python pre-noise path).
    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, level).unwrap();
    let mut noisy_a = Array2::<f64>::zeros((25, 1));
    let mut noisy_b = Array2::<f64>::zeros((25, 2));
    for row in 0..25 {
        noisy_a[[row, 0]] = block_a[[row, 0]] + normal.sample(&mut rng);
    }
    for row in 0..25 {
        for col in 0..2 {
            noisy_b[[row, col]] = block_b[[row, col]] + normal.sample(&mut rng);
        }
    }

    let seeded = KlConfig::new(3)
        .unwrap()
        .with_minkowski_p(2.0)
        .unwrap()
        .with_noise(level, Some(seed))
        .unwrap();
    let got = kl_entropy(
        &[block_a.view(), block_b.view()],
        &seeded,
        OutputRequest::LocalAndGlobal,
        cpu(),
    )
    .unwrap();
    let pre_noise = KlConfig::new(3).unwrap().with_minkowski_p(2.0).unwrap();
    let expected = kl_entropy(
        &[noisy_a.view(), noisy_b.view()],
        &pre_noise,
        OutputRequest::LocalAndGlobal,
        cpu(),
    )
    .unwrap();
    assert_eq!(got.global.to_bits(), expected.global.to_bits());
    assert_eq!(
        got.local
            .as_ref()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
            .local
            .as_ref()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );

    // Swapping block order changes the deterministic noise assignment.
    let swapped = kl_entropy(
        &[block_b.view(), block_a.view()],
        &seeded,
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_ne!(got.global.to_bits(), swapped.global.to_bits());

    // Noise that overflows finite extreme input is rejected, not propagated.
    let huge = array![[f64::MAX], [f64::MAX]];
    let mut saw_overflow = false;
    for seed in 0..128u64 {
        let cfg = KlConfig::new(1)
            .unwrap()
            .with_noise(f64::MAX, Some(seed))
            .unwrap();
        match kl_entropy(&[huge.view()], &cfg, OutputRequest::GlobalOnly, cpu()) {
            Err(ExpfamError::NonFiniteInput { .. }) => {
                saw_overflow = true;
                break;
            }
            Ok(_) => {}
            Err(other) => panic!("unexpected noise overflow error: {other:?}"),
        }
    }
    assert!(saw_overflow, "expected post-noise overflow to be rejected");
}

// ---------------------------------------------------------------------------
// Constant / duplicate / small-sample edge cases
// ---------------------------------------------------------------------------

#[test]
fn constant_duplicate_and_single_sample_edges_are_structured_or_match_core() {
    let global = OutputRequest::GlobalOnly;
    let local = OutputRequest::LocalAndGlobal;

    // Constant 2-D/rank-zero data is valid for kNN and matches the core
    // zero-distance semantics (no covariance rank requirement).
    let constant = Array2::from_elem((8, 2), 3.5);
    let kl = KlConfig::new(3).unwrap().with_minkowski_p(2.0).unwrap();
    let res = kl_entropy(&[constant.view()], &kl, local, cpu()).unwrap();
    assert_eq!(res.global, 0.0);
    assert_eq!(res.local.as_ref().unwrap().to_vec(), vec![0.0; 8]);
    let renyi = renyi_entropy(
        &[constant.view()],
        &RenyiConfig::new(3, 0.5).unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_eq!(
        renyi.global,
        const_renyi(2, &constant, 3, 0.5, MinkowskiP::TWO, std::f64::consts::E)
    );
    let tsallis = tsallis_entropy(
        &[constant.view()],
        &TsallisConfig::new(3, 0.5).unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_eq!(
        tsallis.global,
        const_tsallis(2, &constant, 3, 0.5, MinkowskiP::TWO, std::f64::consts::E)
    );

    // N = 1 self-queries cannot form a neighbor: structured errors, no panic.
    let one = array![[5.0]];
    assert!(matches!(
        kl_entropy(&[one.view()], &kl, global, cpu()),
        Err(ExpfamError::InsufficientSelfSamples { .. })
    ));
    assert!(matches!(
        renyi_entropy(
            &[one.view()],
            &RenyiConfig::new(1, 0.5).unwrap(),
            global,
            cpu()
        ),
        Err(ExpfamError::InsufficientSelfSamples { .. })
    ));
    assert!(matches!(
        tsallis_entropy(
            &[one.view()],
            &TsallisConfig::new(1, 0.5).unwrap(),
            global,
            cpu()
        ),
        Err(ExpfamError::InsufficientSelfSamples { .. })
    ));

    // N = 1 is still a valid reference cloud for cross-entropy when k = 1.
    let one_ref = array![[5.0]];
    let query = lcg_matrix(4, 1, 107);
    let kl1 = KlConfig::new(1).unwrap().with_minkowski_p(2.0).unwrap();
    let cross = kl_cross_entropy(&[query.view()], &[one_ref.view()], &kl1, cpu()).unwrap();
    let want = const_kl_cross(
        1,
        &query,
        &one_ref,
        1,
        KsgType::Type1,
        MinkowskiP::TWO,
        std::f64::consts::E,
    );
    assert_global_close(cross.global, want, "KL cross N=1 reference");
    let renyi_cross = renyi_cross_entropy(
        &[query.view()],
        &[one_ref.view()],
        &RenyiConfig::new(1, 0.5).unwrap(),
        cpu(),
    )
    .unwrap();
    let want = const_renyi_cross(
        1,
        &query,
        &one_ref,
        1,
        0.5,
        MinkowskiP::TWO,
        std::f64::consts::E,
    );
    assert_global_close(renyi_cross.global, want, "Renyi cross N=1 reference");
    let tsallis_cross = tsallis_cross_entropy(
        &[query.view()],
        &[one_ref.view()],
        &TsallisConfig::new(1, 0.5).unwrap(),
        cpu(),
    )
    .unwrap();
    let want = const_tsallis_cross(
        1,
        &query,
        &one_ref,
        1,
        0.5,
        MinkowskiP::TWO,
        std::f64::consts::E,
    );
    assert_global_close(tsallis_cross.global, want, "Tsallis cross N=1 reference");

    // Empty entropy data errors (unlike the const wrapper's NaN/0 sentinel).
    let empty = Array2::<f64>::zeros((0, 1));
    assert!(matches!(
        kl_entropy(&[empty.view()], &kl, global, cpu()),
        Err(ExpfamError::EmptyData)
    ));
    assert!(matches!(
        renyi_entropy(
            &[empty.view()],
            &RenyiConfig::new(1, 0.5).unwrap(),
            global,
            cpu()
        ),
        Err(ExpfamError::EmptyData)
    ));
}

// ---------------------------------------------------------------------------
// Workers and force_cpu
// ---------------------------------------------------------------------------

#[test]
fn worker_policies_are_equivalent_for_runtime_measures() {
    let data = lcg_matrix(30, 2, 113);
    let reference = lcg_matrix(35, 2, 127);
    let kl = KlConfig::new(3).unwrap().with_minkowski_p(1.5).unwrap();
    let renyi = RenyiConfig::new(3, 0.5).unwrap();
    let tsallis = TsallisConfig::new(3, 1.5).unwrap();

    let policies = [
        WorkerPolicy::Default,
        WorkerPolicy::Serial,
        WorkerPolicy::Threads(1),
        WorkerPolicy::Threads(2),
    ];
    let baseline_kl = kl_entropy(
        &[data.view()],
        &kl,
        OutputRequest::LocalAndGlobal,
        policies[0],
    )
    .unwrap();
    let baseline_kl_cross =
        kl_cross_entropy(&[data.view()], &[reference.view()], &kl, policies[0]).unwrap();
    let baseline_renyi = renyi_entropy(
        &[data.view()],
        &renyi,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();
    let baseline_renyi_cross =
        renyi_cross_entropy(&[data.view()], &[reference.view()], &renyi, policies[0]).unwrap();
    let baseline_tsallis = tsallis_entropy(
        &[data.view()],
        &tsallis,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();
    let baseline_tsallis_cross =
        tsallis_cross_entropy(&[data.view()], &[reference.view()], &tsallis, policies[0]).unwrap();

    for policy in policies {
        assert_eq!(
            kl_entropy(&[data.view()], &kl, OutputRequest::LocalAndGlobal, policy).unwrap(),
            baseline_kl,
            "KL entropy {policy:?}"
        );
        assert_eq!(
            kl_cross_entropy(&[data.view()], &[reference.view()], &kl, policy).unwrap(),
            baseline_kl_cross,
            "KL cross {policy:?}"
        );
        assert_eq!(
            renyi_entropy(&[data.view()], &renyi, OutputRequest::GlobalOnly, policy).unwrap(),
            baseline_renyi,
            "Renyi {policy:?}"
        );
        assert_eq!(
            renyi_cross_entropy(&[data.view()], &[reference.view()], &renyi, policy).unwrap(),
            baseline_renyi_cross,
            "Renyi cross {policy:?}"
        );
        assert_eq!(
            tsallis_entropy(&[data.view()], &tsallis, OutputRequest::GlobalOnly, policy).unwrap(),
            baseline_tsallis,
            "Tsallis {policy:?}"
        );
        assert_eq!(
            tsallis_cross_entropy(&[data.view()], &[reference.view()], &tsallis, policy).unwrap(),
            baseline_tsallis_cross,
            "Tsallis cross {policy:?}"
        );
    }
}

#[test]
fn force_cpu_propagates_and_falls_back_consistently_below_gpu_gates() {
    // Small data sits below the expfam GPU gates, and unsupported metrics
    // (anything other than p=2/+inf) always decline the GPU tier, so this
    // exercises the CPU/fallback path without requiring a hardware adapter.
    let data = lcg_matrix(32, 3, 131);
    let reference = lcg_matrix(36, 3, 137);
    for p in METRICS {
        let kl_cpu = KlConfig::new(3)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_force_cpu(true);
        let kl_gpu = kl_cpu.clone().with_force_cpu(false);
        assert!(kl_cpu.force_cpu);
        let output = OutputRequest::LocalAndGlobal;
        let forced = kl_entropy(&[data.view()], &kl_cpu, output, cpu()).unwrap();
        let eligible = kl_entropy(&[data.view()], &kl_gpu, output, cpu()).unwrap();
        assert_eq!(forced.global.to_bits(), eligible.global.to_bits());
        assert_eq!(forced.local, eligible.local);
        let forced_cross =
            kl_cross_entropy(&[data.view()], &[reference.view()], &kl_cpu, cpu()).unwrap();
        let eligible_cross =
            kl_cross_entropy(&[data.view()], &[reference.view()], &kl_gpu, cpu()).unwrap();
        assert_eq!(
            forced_cross.global.to_bits(),
            eligible_cross.global.to_bits()
        );

        let renyi_cpu = RenyiConfig::new(3, 0.5)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_force_cpu(true);
        let renyi_gpu = renyi_cpu.clone().with_force_cpu(false);
        let forced =
            renyi_entropy(&[data.view()], &renyi_cpu, OutputRequest::GlobalOnly, cpu()).unwrap();
        let eligible =
            renyi_entropy(&[data.view()], &renyi_gpu, OutputRequest::GlobalOnly, cpu()).unwrap();
        assert_eq!(forced.global.to_bits(), eligible.global.to_bits());

        let tsallis_cpu = TsallisConfig::new(3, 0.5)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_force_cpu(true);
        let tsallis_gpu = tsallis_cpu.clone().with_force_cpu(false);
        let forced = tsallis_entropy(
            &[data.view()],
            &tsallis_cpu,
            OutputRequest::GlobalOnly,
            cpu(),
        )
        .unwrap();
        let eligible = tsallis_entropy(
            &[data.view()],
            &tsallis_gpu,
            OutputRequest::GlobalOnly,
            cpu(),
        )
        .unwrap();
        assert_eq!(forced.global.to_bits(), eligible.global.to_bits());
    }

    // Metric GPU eligibility matches the shared metric API (p=2/+inf only).
    assert!(MinkowskiP::TWO.gpu_supported());
    assert!(MinkowskiP::INF.gpu_supported());
    for p in [1.0, 1.5, 3.0] {
        assert!(!MinkowskiP::new(p).gpu_supported());
    }
}

#[test]
fn renyi_tsallis_entropy_and_cross_noise_zero_seeded_and_pre_noise() {
    let a = lcg_matrix(24, 1, 401);
    let b = lcg_matrix(24, 2, 409);
    let p_a = lcg_matrix(18, 1, 419);
    let p_b = lcg_matrix(18, 1, 421);
    let q_a = lcg_matrix(22, 1, 431);
    let q_b = lcg_matrix(22, 1, 433);
    let level = 0.03;
    let seed = 2026;
    let global = OutputRequest::GlobalOnly;

    let pre_entropy = pre_noise_blocks(&[&a, &b], level, seed);
    let pre_entropy_views = views(&pre_entropy);
    let pre_entropy_swapped = pre_noise_blocks(&[&b, &a], level, seed);
    let pre_entropy_swapped_views = views(&pre_entropy_swapped);
    let pre_cross = pre_noise_blocks(&[&p_a, &p_b, &q_a, &q_b], level, seed);
    let pre_cross_views = views(&pre_cross);
    let pre_cross_swapped = pre_noise_blocks(&[&p_b, &p_a, &q_a, &q_b], level, seed);
    let pre_cross_swapped_views = views(&pre_cross_swapped);

    let renyi_default = RenyiConfig::new(3, 0.75).unwrap();
    let renyi_zero = renyi_default.clone().with_noise(0.0, Some(seed)).unwrap();
    let renyi_neg_zero = renyi_default.clone().with_noise(-0.0, Some(seed)).unwrap();
    let renyi_seeded = renyi_default.clone().with_noise(level, Some(seed)).unwrap();
    let renyi_other = renyi_default
        .clone()
        .with_noise(level, Some(seed + 1))
        .unwrap();
    let renyi_unseeded = renyi_default.clone().with_noise(level, None).unwrap();
    let renyi_variants = NoiseVariants {
        default: &renyi_default,
        zero: [&renyi_zero, &renyi_neg_zero],
        seeded: &renyi_seeded,
        other_seed: &renyi_other,
        unseeded: &renyi_unseeded,
    };

    let renyi_pre_entropy = assert_seeded_noise_contract(
        "Renyi entropy",
        &renyi_variants,
        |cfg| {
            renyi_entropy(&[a.view(), b.view()], cfg, global, cpu())
                .unwrap()
                .global
        },
        || {
            renyi_entropy(&pre_entropy_views, &renyi_default, global, cpu())
                .unwrap()
                .global
        },
    );
    let renyi_pre_entropy_swapped =
        renyi_entropy(&pre_entropy_swapped_views, &renyi_default, global, cpu())
            .unwrap()
            .global;
    let renyi_seeded_swapped = renyi_entropy(&[b.view(), a.view()], &renyi_seeded, global, cpu())
        .unwrap()
        .global;
    assert_eq!(
        renyi_seeded_swapped.to_bits(),
        renyi_pre_entropy_swapped.to_bits()
    );
    assert_ne!(
        renyi_pre_entropy_swapped.to_bits(),
        renyi_pre_entropy.to_bits()
    );

    let renyi_pre_cross = assert_seeded_noise_contract(
        "Renyi cross entropy",
        &renyi_variants,
        |cfg| {
            renyi_cross_entropy(
                &[p_a.view(), p_b.view()],
                &[q_a.view(), q_b.view()],
                cfg,
                cpu(),
            )
            .unwrap()
            .global
        },
        || {
            renyi_cross_entropy(
                &pre_cross_views[..2],
                &pre_cross_views[2..],
                &renyi_default,
                cpu(),
            )
            .unwrap()
            .global
        },
    );
    let renyi_pre_cross_swapped = renyi_cross_entropy(
        &pre_cross_swapped_views[..2],
        &pre_cross_swapped_views[2..],
        &renyi_default,
        cpu(),
    )
    .unwrap()
    .global;
    let renyi_seeded_cross_swapped = renyi_cross_entropy(
        &[p_b.view(), p_a.view()],
        &[q_a.view(), q_b.view()],
        &renyi_seeded,
        cpu(),
    )
    .unwrap()
    .global;
    assert_eq!(
        renyi_seeded_cross_swapped.to_bits(),
        renyi_pre_cross_swapped.to_bits()
    );
    assert_ne!(renyi_pre_cross_swapped.to_bits(), renyi_pre_cross.to_bits());

    let tsallis_default = TsallisConfig::new(3, 0.5).unwrap();
    let tsallis_zero = tsallis_default.clone().with_noise(0.0, Some(seed)).unwrap();
    let tsallis_neg_zero = tsallis_default
        .clone()
        .with_noise(-0.0, Some(seed))
        .unwrap();
    let tsallis_seeded = tsallis_default
        .clone()
        .with_noise(level, Some(seed))
        .unwrap();
    let tsallis_other = tsallis_default
        .clone()
        .with_noise(level, Some(seed + 1))
        .unwrap();
    let tsallis_unseeded = tsallis_default.clone().with_noise(level, None).unwrap();
    let tsallis_variants = NoiseVariants {
        default: &tsallis_default,
        zero: [&tsallis_zero, &tsallis_neg_zero],
        seeded: &tsallis_seeded,
        other_seed: &tsallis_other,
        unseeded: &tsallis_unseeded,
    };

    let tsallis_pre_entropy = assert_seeded_noise_contract(
        "Tsallis entropy",
        &tsallis_variants,
        |cfg| {
            tsallis_entropy(&[a.view(), b.view()], cfg, global, cpu())
                .unwrap()
                .global
        },
        || {
            tsallis_entropy(&pre_entropy_views, &tsallis_default, global, cpu())
                .unwrap()
                .global
        },
    );
    let tsallis_pre_entropy_swapped =
        tsallis_entropy(&pre_entropy_swapped_views, &tsallis_default, global, cpu())
            .unwrap()
            .global;
    let tsallis_seeded_swapped =
        tsallis_entropy(&[b.view(), a.view()], &tsallis_seeded, global, cpu())
            .unwrap()
            .global;
    assert_eq!(
        tsallis_seeded_swapped.to_bits(),
        tsallis_pre_entropy_swapped.to_bits()
    );
    assert_ne!(
        tsallis_pre_entropy_swapped.to_bits(),
        tsallis_pre_entropy.to_bits()
    );

    let tsallis_pre_cross = assert_seeded_noise_contract(
        "Tsallis cross entropy",
        &tsallis_variants,
        |cfg| {
            tsallis_cross_entropy(
                &[p_a.view(), p_b.view()],
                &[q_a.view(), q_b.view()],
                cfg,
                cpu(),
            )
            .unwrap()
            .global
        },
        || {
            tsallis_cross_entropy(
                &pre_cross_views[..2],
                &pre_cross_views[2..],
                &tsallis_default,
                cpu(),
            )
            .unwrap()
            .global
        },
    );
    let tsallis_pre_cross_swapped = tsallis_cross_entropy(
        &pre_cross_swapped_views[..2],
        &pre_cross_swapped_views[2..],
        &tsallis_default,
        cpu(),
    )
    .unwrap()
    .global;
    let tsallis_seeded_cross_swapped = tsallis_cross_entropy(
        &[p_b.view(), p_a.view()],
        &[q_a.view(), q_b.view()],
        &tsallis_seeded,
        cpu(),
    )
    .unwrap()
    .global;
    assert_eq!(
        tsallis_seeded_cross_swapped.to_bits(),
        tsallis_pre_cross_swapped.to_bits()
    );
    assert_ne!(
        tsallis_pre_cross_swapped.to_bits(),
        tsallis_pre_cross.to_bits()
    );
}

#[test]
fn renyi_tsallis_noise_overflow_metrics_workers_and_force_cpu() {
    let global = OutputRequest::GlobalOnly;
    let huge = array![[f64::MAX], [f64::MAX]];
    assert_noise_overflow(
        "Renyi entropy",
        |seed| {
            RenyiConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| renyi_entropy(&[huge.view()], cfg, global, cpu()).map(|result| result.global),
    );
    assert_noise_overflow(
        "Renyi cross entropy",
        |seed| {
            RenyiConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| {
            renyi_cross_entropy(&[huge.view()], &[huge.view()], cfg, cpu())
                .map(|result| result.global)
        },
    );
    assert_noise_overflow(
        "Tsallis entropy",
        |seed| {
            TsallisConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| tsallis_entropy(&[huge.view()], cfg, global, cpu()).map(|result| result.global),
    );
    assert_noise_overflow(
        "Tsallis cross entropy",
        |seed| {
            TsallisConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| {
            tsallis_cross_entropy(&[huge.view()], &[huge.view()], cfg, cpu())
                .map(|result| result.global)
        },
    );

    let data = lcg_matrix(18, 2, 443);
    let reference = lcg_matrix(20, 2, 449);
    let level = 0.02;
    let seed = 77;
    for p in METRICS {
        let renyi_primary = RenyiConfig::new(3, 0.75)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_noise(level, Some(seed))
            .unwrap()
            .with_force_cpu(true);
        let renyi_alt = renyi_primary.clone().with_force_cpu(false);
        assert_policy_and_alt_bits_equal(&renyi_primary, &renyi_alt, |cfg, policy| {
            renyi_entropy(&[data.view()], cfg, global, policy)
                .unwrap()
                .global
        });
        assert_policy_and_alt_bits_equal(&renyi_primary, &renyi_alt, |cfg, policy| {
            renyi_cross_entropy(&[data.view()], &[reference.view()], cfg, policy)
                .unwrap()
                .global
        });

        let tsallis_primary = TsallisConfig::new(3, 0.75)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_noise(level, Some(seed))
            .unwrap()
            .with_force_cpu(true);
        let tsallis_alt = tsallis_primary.clone().with_force_cpu(false);
        assert_policy_and_alt_bits_equal(&tsallis_primary, &tsallis_alt, |cfg, policy| {
            tsallis_entropy(&[data.view()], cfg, global, policy)
                .unwrap()
                .global
        });
        assert_policy_and_alt_bits_equal(&tsallis_primary, &tsallis_alt, |cfg, policy| {
            tsallis_cross_entropy(&[data.view()], &[reference.view()], cfg, policy)
                .unwrap()
                .global
        });
    }

    let mut bad_renyi = RenyiConfig::new(2, 0.5).unwrap();
    bad_renyi.noise.level = -0.1;
    assert!(matches!(
        renyi_entropy(&[data.view()], &bad_renyi, global, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    assert!(matches!(
        renyi_cross_entropy(&[data.view()], &[reference.view()], &bad_renyi, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    let mut bad_tsallis = TsallisConfig::new(2, 0.5).unwrap();
    bad_tsallis.noise.level = f64::INFINITY;
    assert!(matches!(
        tsallis_entropy(&[data.view()], &bad_tsallis, global, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    assert!(matches!(
        tsallis_cross_entropy(&[data.view()], &[reference.view()], &bad_tsallis, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));
}
