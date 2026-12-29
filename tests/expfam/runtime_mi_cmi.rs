// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "expfam-runtime")]

//! Tests for the runtime-dimensional expfam mutual-information / CMI API.

use super::runtime_support::{
    NoiseVariants, assert_noise_overflow, assert_policy_and_alt_bits_equal,
    assert_seeded_noise_contract, pre_noise_blocks, views,
};
use infomeasure::estimators::KsgType;
use infomeasure::estimators::approaches::MinkowskiP;
use infomeasure::estimators::approaches::expfam::ksg::{
    KsgConditionalMutualInformation, KsgMutualInformation2, KsgMutualInformation3,
    KsgMutualInformation4, KsgMutualInformation5, KsgMutualInformation6,
};
use infomeasure::estimators::approaches::expfam::renyi::{
    RenyiConditionalMutualInformation, RenyiMutualInformation2, RenyiMutualInformation3,
    RenyiMutualInformation6,
};
use infomeasure::estimators::approaches::expfam::tsallis::{
    TsallisConditionalMutualInformation, TsallisMutualInformation2, TsallisMutualInformation3,
    TsallisMutualInformation6,
};
use infomeasure::estimators::approaches::expfam::{
    ExpfamError, KsgCmiConfig, KsgConfig, KsgMiConfig, MAX_DIMENSION, NoiseConfig, OutputRequest,
    RenyiCmiConfig, RenyiConfig, RenyiMiConfig, TsallisCmiConfig, TsallisConfig, TsallisMiConfig,
    WorkerPolicy, ksg_cmi, ksg_mi, renyi_cmi, renyi_entropy, renyi_mi, tsallis_cmi,
    tsallis_entropy, tsallis_mi,
};
use infomeasure::estimators::traits::{GlobalValue, LocalValues};
use ndarray::{Array1, Array2, ArrayView2, array, s};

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

fn assert_close(got: f64, want: f64, context: &str) {
    let tolerance = 1e-10 * (1.0 + want.abs());
    assert!(
        (got - want).abs() <= tolerance,
        "{context}: got {got}, want {want} (diff {})",
        (got - want).abs()
    );
}

fn assert_locals_close(got: &Array1<f64>, want: &[f64], context: &str) {
    assert_eq!(got.len(), want.len(), "{context}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_close(*g, *w, &format!("{context}[{i}]"));
    }
}

fn fixture_xyz() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let x = array![
        [0.0],
        [1.0],
        [2.0],
        [0.5],
        [1.5],
        [3.0],
        [2.5],
        [0.25],
        [1.25],
        [2.75],
        [4.0],
        [0.75]
    ];
    let y = array![
        [0.1],
        [0.9],
        [0.2],
        [1.3],
        [0.4],
        [2.0],
        [1.1],
        [0.7],
        [1.8],
        [2.3],
        [0.6],
        [2.6]
    ];
    let z = array![
        [0.3],
        [1.1],
        [1.9],
        [0.8],
        [2.2],
        [1.4],
        [0.5],
        [2.4],
        [0.15],
        [1.65],
        [2.8],
        [1.0]
    ];
    (x, y, z)
}

// ---------------------------------------------------------------------------
// Config validation
// ---------------------------------------------------------------------------

#[test]
fn ksg_and_mi_config_aliases_validate_like_c1a() {
    let ksg = KsgMiConfig::new(2).unwrap();
    assert_eq!(ksg, KsgConfig::new(2).unwrap());
    assert_eq!(ksg.metric, MinkowskiP::INF, "KSG defaults to Chebyshev");
    assert_eq!(ksg.ksg_type, KsgType::Type1);
    assert!(!ksg.force_cpu);
    assert_eq!(KsgCmiConfig::new(3).unwrap().k, 3);
    assert_eq!(RenyiMiConfig::new(2, 0.5).unwrap().metric, MinkowskiP::TWO);
    assert_eq!(RenyiCmiConfig::new(2, 0.5).unwrap().metric, MinkowskiP::TWO);
    assert_eq!(
        TsallisMiConfig::new(2, 0.5).unwrap().metric,
        MinkowskiP::TWO
    );
    assert_eq!(
        TsallisCmiConfig::new(2, 0.5).unwrap().metric,
        MinkowskiP::TWO
    );

    assert!(matches!(
        KsgConfig::new(0),
        Err(ExpfamError::InvalidK { k: 0 })
    ));
    for base in [0.0, -1.0, 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            KsgConfig::new(2).unwrap().with_base(base),
            Err(ExpfamError::InvalidBase { .. })
        ));
    }
    for p in [f64::NAN, 0.0, 0.5, 0.999, -1.0, f64::NEG_INFINITY] {
        assert!(matches!(
            KsgConfig::new(2).unwrap().with_minkowski_p(p),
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
            KsgConfig::new(2).unwrap().with_noise(level, None),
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
                .with_noise(level, Some(3)),
            Err(ExpfamError::InvalidNoise { .. })
        ));
    }
    let custom_noise = NoiseConfig::seeded(0.01, 5).unwrap();
    assert_eq!(
        RenyiMiConfig::new(2, 0.5)
            .unwrap()
            .with_noise_config(custom_noise)
            .unwrap()
            .noise,
        custom_noise
    );
    assert_eq!(
        TsallisCmiConfig::new(2, 0.5)
            .unwrap()
            .with_noise_config(custom_noise)
            .unwrap()
            .noise,
        custom_noise
    );
    let mut bad_renyi_noise = RenyiConfig::new(2, 0.5).unwrap();
    bad_renyi_noise.noise.level = -0.25;
    assert!(matches!(
        bad_renyi_noise.validate(),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    let mut bad_tsallis_noise = TsallisConfig::new(2, 0.5).unwrap();
    bad_tsallis_noise.noise.level = f64::NAN;
    assert!(matches!(
        bad_tsallis_noise.validate(),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    let canonical = KsgConfig::new(2)
        .unwrap()
        .with_minkowski_p(f64::INFINITY)
        .unwrap();
    assert_eq!(canonical.metric, MinkowskiP::INF);
    assert_eq!(
        KsgConfig::new(2)
            .unwrap()
            .with_type(KsgType::Type2)
            .ksg_type,
        KsgType::Type2
    );
    assert!(
        TsallisConfig::new(2, 0.5)
            .unwrap()
            .with_base(f64::NAN)
            .is_ok()
    );
    assert!(matches!(
        TsallisConfig::new(2, 1.0).unwrap().with_base(1.0),
        Err(ExpfamError::InvalidBase { .. })
    ));
}

// ---------------------------------------------------------------------------
// Validation and structured errors
// ---------------------------------------------------------------------------

#[test]
fn mi_validation_errors_are_structured() {
    let global = OutputRequest::GlobalOnly;
    let data = lcg_matrix(12, 2, 11);
    let other = lcg_matrix(12, 1, 13);
    let ksg = KsgConfig::new(2).unwrap();
    let renyi = RenyiConfig::new(2, 0.5).unwrap();
    let tsallis = TsallisConfig::new(2, 0.5).unwrap();

    assert!(matches!(
        ksg_mi(&[], &ksg, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 0
        })
    ));
    assert!(matches!(
        ksg_mi(&[data.view()], &ksg, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        renyi_mi(&[data.view()], &renyi, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        tsallis_mi(&[data.view()], &tsallis, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 1
        })
    ));

    let empty_rows = Array2::<f64>::zeros((0, 2));
    assert!(matches!(
        ksg_mi(&[empty_rows.view(), empty_rows.view()], &ksg, global, cpu()),
        Err(ExpfamError::EmptyData)
    ));
    let empty_cols = Array2::<f64>::zeros((12, 0));
    assert!(matches!(
        ksg_mi(&[data.view(), empty_cols.view()], &ksg, global, cpu()),
        Err(ExpfamError::EmptyColumns { block: 1 })
    ));

    let shorter = lcg_matrix(10, 1, 17);
    assert!(matches!(
        ksg_mi(&[data.view(), shorter.view()], &ksg, global, cpu()),
        Err(ExpfamError::RowCountMismatch {
            expected: 12,
            actual: 10
        })
    ));
    assert!(matches!(
        renyi_mi(&[data.view(), shorter.view()], &renyi, global, cpu()),
        Err(ExpfamError::RowCountMismatch { .. })
    ));
    assert!(matches!(
        tsallis_mi(&[data.view(), shorter.view()], &tsallis, global, cpu()),
        Err(ExpfamError::RowCountMismatch { .. })
    ));

    let mut bad = data.clone();
    bad[[4, 1]] = f64::NAN;
    assert!(matches!(
        ksg_mi(&[data.view(), bad.view()], &ksg, global, cpu()),
        Err(ExpfamError::NonFiniteInput { row: 4, column: 3 })
    ));

    let wide = lcg_matrix(12, MAX_DIMENSION + 1, 19);
    assert!(matches!(
        ksg_mi(&[wide.view()], &ksg, global, cpu()),
        Err(ExpfamError::TooFewVariables { .. })
    ));
    let wide_a = lcg_matrix(12, 17, 23);
    let wide_b = lcg_matrix(12, 16, 29);
    assert!(matches!(
        ksg_mi(&[wide_a.view(), wide_b.view()], &ksg, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        renyi_mi(&[wide_a.view(), wide_b.view()], &renyi, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        tsallis_mi(&[wide_a.view(), wide_b.view()], &tsallis, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));

    let one = array![[1.0]];
    assert!(matches!(
        ksg_mi(&[one.view(), one.view()], &ksg, global, cpu()),
        Err(ExpfamError::InsufficientSelfSamples { k: 2, n_samples: 1 })
    ));
    assert!(matches!(
        renyi_mi(
            &[one.view(), one.view()],
            &RenyiConfig::new(1, 0.5).unwrap(),
            global,
            cpu()
        ),
        Err(ExpfamError::InsufficientSelfSamples { k: 1, n_samples: 1 })
    ));
    assert!(matches!(
        tsallis_mi(
            &[one.view(), one.view()],
            &TsallisConfig::new(1, 0.5).unwrap(),
            global,
            cpu()
        ),
        Err(ExpfamError::InsufficientSelfSamples { k: 1, n_samples: 1 })
    ));

    assert!(matches!(
        ksg_mi(
            &[data.view(), other.view()],
            &ksg,
            global,
            WorkerPolicy::Threads(0)
        ),
        Err(ExpfamError::InvalidWorkers { workers: 0 })
    ));
    let mut bad_noise = ksg.clone();
    bad_noise.noise.level = -0.5;
    assert!(matches!(
        ksg_mi(&[data.view(), other.view()], &bad_noise, global, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));

    // Local values are unsupported for Rényi/Tsallis MI.
    let local = OutputRequest::LocalAndGlobal;
    assert!(matches!(
        renyi_mi(&[data.view(), other.view()], &renyi, local, cpu()),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));
    assert!(matches!(
        tsallis_mi(&[data.view(), other.view()], &tsallis, local, cpu()),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));
}

#[test]
fn cmi_validation_errors_are_structured() {
    let global = OutputRequest::GlobalOnly;
    let x = lcg_matrix(12, 2, 31);
    let y = lcg_matrix(12, 1, 37);
    let z = lcg_matrix(12, 2, 41);
    let ksg = KsgConfig::new(2).unwrap();
    let renyi = RenyiConfig::new(2, 0.5).unwrap();
    let tsallis = TsallisConfig::new(2, 0.5).unwrap();

    assert!(matches!(
        ksg_cmi(&[], &[z.view()], &ksg, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 0
        })
    ));
    assert!(matches!(
        ksg_cmi(&[x.view()], &[z.view()], &ksg, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        ksg_cmi(
            &[x.view(), y.view(), z.view()],
            &[z.view()],
            &ksg,
            global,
            cpu()
        ),
        Err(ExpfamError::TooManyVariables {
            maximum: 2,
            actual: 3
        })
    ));
    assert!(matches!(
        ksg_cmi(&[x.view(), y.view()], &[], &ksg, global, cpu()),
        Err(ExpfamError::TooFewConditionBlocks {
            minimum: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        renyi_cmi(&[], &[z.view()], &renyi, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 0
        })
    ));
    assert!(matches!(
        renyi_cmi(&[x.view()], &[z.view()], &renyi, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        tsallis_cmi(&[], &[z.view()], &tsallis, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 0
        })
    ));
    assert!(matches!(
        tsallis_cmi(&[x.view()], &[z.view()], &tsallis, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        renyi_cmi(&[x.view(), y.view()], &[], &renyi, global, cpu()),
        Err(ExpfamError::TooFewConditionBlocks { .. })
    ));
    assert!(matches!(
        tsallis_cmi(&[x.view(), y.view()], &[], &tsallis, global, cpu()),
        Err(ExpfamError::TooFewConditionBlocks { .. })
    ));

    let empty_rows = Array2::<f64>::zeros((0, 2));
    assert!(matches!(
        ksg_cmi(
            &[x.view(), y.view()],
            &[empty_rows.view()],
            &ksg,
            global,
            cpu()
        ),
        Err(ExpfamError::EmptyData)
    ));
    let empty_cols = Array2::<f64>::zeros((12, 0));
    assert!(matches!(
        ksg_cmi(
            &[x.view(), y.view()],
            &[z.view(), empty_cols.view()],
            &ksg,
            global,
            cpu()
        ),
        Err(ExpfamError::EmptyColumns { block: 1 })
    ));
    let shorter = lcg_matrix(10, 1, 43);
    assert!(matches!(
        ksg_cmi(
            &[x.view(), y.view()],
            &[shorter.view()],
            &ksg,
            global,
            cpu()
        ),
        Err(ExpfamError::RowCountMismatch {
            expected: 12,
            actual: 10
        })
    ));
    let mut bad = z.clone();
    bad[[7, 1]] = f64::INFINITY;
    assert!(matches!(
        ksg_cmi(&[x.view(), y.view()], &[bad.view()], &ksg, global, cpu()),
        Err(ExpfamError::NonFiniteInput { row: 7, column: 1 })
    ));
    assert!(matches!(
        renyi_cmi(&[x.view(), y.view()], &[bad.view()], &renyi, global, cpu()),
        Err(ExpfamError::NonFiniteInput { row: 7, column: 1 })
    ));
    assert!(matches!(
        tsallis_cmi(
            &[x.view(), y.view()],
            &[bad.view()],
            &tsallis,
            global,
            cpu()
        ),
        Err(ExpfamError::NonFiniteInput { row: 7, column: 1 })
    ));

    // Joint (X, Y, Z) dimension is capped at 32; report total 33, not a partial
    // X+Y dimension.
    let x16 = lcg_matrix(12, 16, 47);
    let y8 = lcg_matrix(12, 8, 53);
    let z9 = lcg_matrix(12, 9, 59);
    assert!(matches!(
        ksg_cmi(&[x16.view(), y8.view()], &[z9.view()], &ksg, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        renyi_cmi(
            &[x16.view(), y8.view()],
            &[z9.view()],
            &renyi,
            global,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        tsallis_cmi(
            &[x16.view(), y8.view()],
            &[z9.view()],
            &tsallis,
            global,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));

    let one = array![[1.0]];
    assert!(matches!(
        ksg_cmi(
            &[one.view(), one.view()],
            &[one.view()],
            &ksg,
            global,
            cpu()
        ),
        Err(ExpfamError::InsufficientSelfSamples { k: 2, n_samples: 1 })
    ));

    assert!(matches!(
        ksg_cmi(
            &[x.view(), y.view()],
            &[z.view()],
            &ksg,
            OutputRequest::LocalAndGlobal,
            WorkerPolicy::Threads(0)
        ),
        Err(ExpfamError::InvalidWorkers { workers: 0 })
    ));

    // Local values are unsupported for Rényi/Tsallis CMI.
    assert!(matches!(
        renyi_cmi(
            &[x.view(), y.view()],
            &[z.view()],
            &renyi,
            OutputRequest::LocalAndGlobal,
            cpu()
        ),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));
    assert!(matches!(
        tsallis_cmi(
            &[x.view(), y.view()],
            &[z.view()],
            &tsallis,
            OutputRequest::LocalAndGlobal,
            cpu()
        ),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));
}

// ---------------------------------------------------------------------------
// Python parity fixtures
// ---------------------------------------------------------------------------

#[test]
fn ksg_mi_and_cmi_match_python_fixtures() {
    let (x, y, z) = fixture_xyz();
    let output = OutputRequest::LocalAndGlobal;

    let mi = ksg_mi(
        &[x.view(), y.view()],
        &KsgConfig::new(2).unwrap(),
        output,
        cpu(),
    )
    .unwrap();
    assert_close(mi.global, -0.013290644540643918, "KSG MI fixture global");
    assert_locals_close(
        mi.local.as_ref().unwrap(),
        &[
            -0.0967893217893212,
            0.436544011544012,
            -0.3467893217893212,
            0.10321067821067897,
            0.936544011544012,
            0.436544011544012,
            -0.4063131313131305,
            -0.2634559884559877,
            -0.3467893217893212,
            0.10321067821067897,
            -0.30909090909090864,
            -0.4063131313131305,
        ],
        "KSG MI fixture local",
    );

    let cmi = ksg_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &KsgConfig::new(2).unwrap(),
        output,
        cpu(),
    )
    .unwrap();
    assert_close(cmi.global, 0.06137566137566137, "KSG CMI fixture global");
    assert_locals_close(
        cmi.local.as_ref().unwrap(),
        &[
            0.11666666666666659,
            0.009523809523809379,
            0.009523809523809379,
            -0.46666666666666645,
            0.45000000000000007,
            0.6166666666666666,
            -0.1904761904761908,
            0.45000000000000007,
            0.33333333333333315,
            0.1623015873015875,
            -0.29999999999999993,
            -0.4543650793650792,
        ],
        "KSG CMI fixture local",
    );

    for (ksg_type, mi_expected, cmi_expected) in [
        (KsgType::Type1, -0.013290644540643918, 0.06137566137566137),
        (KsgType::Type2, -0.855056517556517, -0.8385251322751323),
    ] {
        let cfg = KsgConfig::new(2).unwrap().with_type(ksg_type);
        assert_close(
            ksg_mi(
                &[x.view(), y.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap()
            .global,
            mi_expected,
            &format!("KSG MI fixture {ksg_type:?}"),
        );
        assert_close(
            ksg_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap()
            .global,
            cmi_expected,
            &format!("KSG CMI fixture {ksg_type:?}"),
        );
    }

    let base2 = KsgConfig::new(2).unwrap().with_base(2.0).unwrap();
    assert_close(
        ksg_mi(
            &[x.view(), y.view()],
            &base2,
            OutputRequest::GlobalOnly,
            cpu(),
        )
        .unwrap()
        .global,
        -0.019174346969004944,
        "KSG MI fixture base 2",
    );
    let base10 = KsgConfig::new(2).unwrap().with_base(10.0).unwrap();
    assert_close(
        ksg_mi(
            &[x.view(), y.view()],
            &base10,
            OutputRequest::GlobalOnly,
            cpu(),
        )
        .unwrap()
        .global,
        -0.0057720535849392325,
        "KSG MI fixture base 10",
    );
}

#[test]
fn renyi_and_tsallis_mi_cmi_match_python_fixtures() {
    let (x, y, z) = fixture_xyz();
    let global = OutputRequest::GlobalOnly;

    for (alpha, mi_expected, cmi_expected) in [
        (0.5, -0.12131965058301253, -0.6962187075626147),
        (1.0, 0.014490808512900077, -0.8658827742901118),
        (2.0, 0.44343686890261136, -1.3671578121873516),
    ] {
        let cfg = RenyiConfig::new(2, alpha).unwrap();
        let mi = renyi_mi(&[x.view(), y.view()], &cfg, global, cpu()).unwrap();
        assert_close(mi.global, mi_expected, &format!("Renyi MI alpha={alpha}"));
        assert!(mi.local.is_none());
        let cmi = renyi_cmi(&[x.view(), y.view()], &[z.view()], &cfg, global, cpu()).unwrap();
        assert_close(
            cmi.global,
            cmi_expected,
            &format!("Renyi CMI alpha={alpha}"),
        );
        assert!(cmi.local.is_none());
    }
    for (q_value, mi_expected, cmi_expected) in [
        (0.5, -2.7680782388184237, -7.72343012313765),
        (1.0, 0.014490808512900077, -0.8658827742901118),
        (2.0, 0.729223595466717, 0.020910718050770605),
    ] {
        let cfg = TsallisConfig::new(2, q_value).unwrap();
        let mi = tsallis_mi(&[x.view(), y.view()], &cfg, global, cpu()).unwrap();
        assert_close(mi.global, mi_expected, &format!("Tsallis MI q={q_value}"));
        assert!(mi.local.is_none());
        let cmi = tsallis_cmi(&[x.view(), y.view()], &[z.view()], &cfg, global, cpu()).unwrap();
        assert_close(
            cmi.global,
            cmi_expected,
            &format!("Tsallis CMI q={q_value}"),
        );
        assert!(cmi.local.is_none());
    }

    let renyi_base2 = RenyiConfig::new(2, 0.5).unwrap().with_base(2.0).unwrap();
    assert_close(
        renyi_mi(&[x.view(), y.view()], &renyi_base2, global, cpu())
            .unwrap()
            .global,
        -0.17502725825849463,
        "Renyi MI fixture base 2",
    );
    let renyi_base10 = RenyiConfig::new(2, 0.5).unwrap().with_base(10.0).unwrap();
    assert_close(
        renyi_mi(&[x.view(), y.view()], &renyi_base10, global, cpu())
            .unwrap()
            .global,
        -0.05268845479463291,
        "Renyi MI fixture base 10",
    );

    // Tsallis q != 1 ignores base entirely, including unsupported values.
    let natural_mi = tsallis_mi(
        &[x.view(), y.view()],
        &TsallisConfig::new(2, 0.5).unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let natural_cmi = tsallis_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &TsallisConfig::new(2, 0.5).unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    for base in [0.0, -2.0, 1.0, 10.0, f64::NAN] {
        let cfg = TsallisConfig::new(2, 0.5).unwrap().with_base(base).unwrap();
        let mi = tsallis_mi(&[x.view(), y.view()], &cfg, global, cpu()).unwrap();
        assert_close(
            mi.global,
            natural_mi,
            &format!("Tsallis MI ignores base={base}"),
        );
        let cmi = tsallis_cmi(&[x.view(), y.view()], &[z.view()], &cfg, global, cpu()).unwrap();
        assert_close(
            cmi.global,
            natural_cmi,
            &format!("Tsallis CMI ignores base={base}"),
        );
    }
}

#[test]
fn eight_variable_mi_matches_python_fixture() {
    // Deterministic 8-variable dataset with coarse-grid ties; Python reference
    // values were generated with infomeasure's ksg/renyi/tsallis MI on the
    // same data (k=2, noise_level=0, base=e).
    let variables: Vec<Array2<f64>> = (0..8)
        .map(|j| {
            Array2::from_shape_fn((12, 1), |(i, _)| {
                (((i * 3 + j * 5) % 11) as f64) / 4.0 + 0.01 * j as f64
            })
        })
        .collect();
    let views: Vec<ArrayView2<'_, f64>> = variables.iter().map(|v| v.view()).collect();

    let ksg = ksg_mi(
        &views,
        &KsgConfig::new(2).unwrap().with_minkowski_p(2.0).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(ksg.global, -0.9440175565175583, "8-variable KSG MI fixture");

    let renyi = renyi_mi(
        &views,
        &RenyiConfig::new(2, 0.5).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        renyi.global,
        -0.34132986265106524,
        "8-variable Renyi MI fixture",
    );

    let tsallis = tsallis_mi(
        &views,
        &TsallisConfig::new(2, 0.5).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        tsallis.global,
        -328.28971666494914,
        "8-variable Tsallis MI fixture",
    );
}

// ---------------------------------------------------------------------------
// Const-generic parity across variables, metrics and dimensions
// ---------------------------------------------------------------------------

#[test]
fn ksg_mi_cmi_match_const_estimators_across_types_metrics_and_variables() {
    let rows = 28usize;
    let k = 3usize;
    let x = lcg_matrix(rows, 2, 101);
    let y = lcg_matrix(rows, 1, 103);
    let z3 = lcg_matrix(rows, 1, 109);
    let z4 = lcg_matrix(rows, 2, 113);

    for p in METRICS {
        let metric = MinkowskiP::try_new(p).unwrap();
        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            let cfg = KsgConfig::new(k)
                .unwrap()
                .with_type(ksg_type)
                .with_metric(metric)
                .unwrap();

            let mi = ksg_mi(
                &[x.view(), y.view()],
                &cfg,
                OutputRequest::LocalAndGlobal,
                cpu(),
            )
            .unwrap();
            let want = KsgMutualInformation2::<3, 2, 1>::new(&[x.clone(), y.clone()], k, 0.0)
                .with_type(ksg_type)
                .with_metric(metric);
            assert_close(
                mi.global,
                want.global_value(),
                &format!("KSG MI p={p} {ksg_type:?}"),
            );
            assert_locals_close(
                mi.local.as_ref().unwrap(),
                &want.local_values().to_vec(),
                &format!("KSG MI local p={p} {ksg_type:?}"),
            );

            let cmi = ksg_cmi(
                &[x.view(), y.view()],
                &[z3.view()],
                &cfg,
                OutputRequest::LocalAndGlobal,
                cpu(),
            )
            .unwrap();
            let want_cmi = KsgConditionalMutualInformation::<2, 1, 1, 4, 3, 2>::new(
                &[x.clone(), y.clone()],
                &z3,
                k,
                0.0,
            )
            .with_type(ksg_type)
            .with_metric(metric);
            assert_close(
                cmi.global,
                want_cmi.global_value(),
                &format!("KSG CMI p={p} {ksg_type:?}"),
            );
            assert_locals_close(
                cmi.local.as_ref().unwrap(),
                &want_cmi.local_values().to_vec(),
                &format!("KSG CMI local p={p} {ksg_type:?}"),
            );

            // Condition blocks are concatenated into one conditioning space.
            let cmi_multi_cond = ksg_cmi(
                &[x.view(), y.view()],
                &[z3.view(), z4.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let cond_join = concat_columns(&[&z3, &z4]);
            let want_multi = KsgConditionalMutualInformation::<2, 1, 3, 6, 5, 4>::new(
                &[x.clone(), y.clone()],
                &cond_join,
                k,
                0.0,
            )
            .with_type(ksg_type)
            .with_metric(metric);
            assert_close(
                cmi_multi_cond.global,
                want_multi.global_value(),
                &format!("KSG CMI multi-cond p={p} {ksg_type:?}"),
            );
        }
    }

    // 3..=6 variable blocks (mixed dimensions) match the const-generalized
    // suites and the generalized runtime formula.
    let v3 = lcg_matrix(rows, 3, 127);
    let mi3 = ksg_mi(
        &[x.view(), y.view(), v3.view()],
        &KsgConfig::new(k).unwrap(),
        OutputRequest::LocalAndGlobal,
        cpu(),
    )
    .unwrap();
    let want3 =
        KsgMutualInformation3::<6, 2, 1, 3>::new(&[x.clone(), y.clone(), v3.clone()], k, 0.0);
    assert_close(mi3.global, want3.global_value(), "KSG MI 3 vars");
    assert_locals_close(
        mi3.local.as_ref().unwrap(),
        &want3.local_values().to_vec(),
        "KSG MI 3 vars local",
    );

    let v4 = lcg_matrix(rows, 1, 131);
    let v5 = lcg_matrix(rows, 1, 137);
    let v6 = lcg_matrix(rows, 1, 139);
    let mi4 = ksg_mi(
        &[x.view(), y.view(), v3.view(), v4.view()],
        &KsgConfig::new(k).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        mi4.global,
        KsgMutualInformation4::<7, 2, 1, 3, 1>::new(
            &[x.clone(), y.clone(), v3.clone(), v4.clone()],
            k,
            0.0,
        )
        .global_value(),
        "KSG MI 4 vars",
    );

    let mi5 = ksg_mi(
        &[x.view(), y.view(), v3.view(), v4.view(), v5.view()],
        &KsgConfig::new(k).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        mi5.global,
        KsgMutualInformation5::<8, 2, 1, 3, 1, 1>::new(
            &[x.clone(), y.clone(), v3.clone(), v4.clone(), v5.clone()],
            k,
            0.0,
        )
        .global_value(),
        "KSG MI 5 vars",
    );

    let mi6 = ksg_mi(
        &[
            x.view(),
            y.view(),
            v3.view(),
            v4.view(),
            v5.view(),
            v6.view(),
        ],
        &KsgConfig::new(k).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        mi6.global,
        KsgMutualInformation6::<9, 2, 1, 3, 1, 1, 1>::new(
            &[
                x.clone(),
                y.clone(),
                v3.clone(),
                v4.clone(),
                v5.clone(),
                v6.clone(),
            ],
            k,
            0.0,
        )
        .global_value(),
        "KSG MI 6 vars",
    );
}

#[test]
fn renyi_tsallis_mi_cmi_match_const_estimators_across_metrics_and_variables() {
    let rows = 24usize;
    let k = 3usize;
    let x = lcg_matrix(rows, 2, 149);
    let y = lcg_matrix(rows, 1, 151);
    let z = lcg_matrix(rows, 1, 157);
    let z_extra = lcg_matrix(rows, 2, 163);
    let v3 = lcg_matrix(rows, 3, 167);

    for p in METRICS {
        let metric = MinkowskiP::try_new(p).unwrap();
        for (alpha, base) in [
            (0.5, 2.0),
            (1.0, std::f64::consts::E),
            (1.5, 10.0),
            (3.0, std::f64::consts::E),
        ] {
            let cfg = RenyiConfig::new(k, alpha)
                .unwrap()
                .with_metric(metric)
                .unwrap()
                .with_base(base)
                .unwrap();
            let mi = renyi_mi(
                &[x.view(), y.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let want =
                RenyiMutualInformation2::<3, 2, 1>::new(&[x.clone(), y.clone()], k, alpha, 0.0)
                    .with_metric(metric)
                    .with_base(base);
            assert_close(
                mi.global,
                want.global_value(),
                &format!("Renyi MI p={p} alpha={alpha}"),
            );

            let cmi = renyi_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let want_cmi = RenyiConditionalMutualInformation::<2, 1, 1, 4, 3, 2>::new(
                &[x.clone(), y.clone()],
                &z,
                k,
                alpha,
                0.0,
            )
            .with_metric(metric)
            .with_base(base);
            assert_close(
                cmi.global,
                want_cmi.global_value(),
                &format!("Renyi CMI p={p} alpha={alpha}"),
            );

            let cmi_multi_cond = renyi_cmi(
                &[x.view(), y.view()],
                &[z.view(), z_extra.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let cond_join = concat_columns(&[&z, &z_extra]);
            let want_multi = RenyiConditionalMutualInformation::<2, 1, 3, 6, 5, 4>::new(
                &[x.clone(), y.clone()],
                &cond_join,
                k,
                alpha,
                0.0,
            )
            .with_metric(metric)
            .with_base(base);
            assert_close(
                cmi_multi_cond.global,
                want_multi.global_value(),
                &format!("Renyi CMI multi-cond p={p} alpha={alpha}"),
            );
        }

        for (q_value, base) in [
            (0.5, 2.0),
            (1.0, std::f64::consts::E),
            (1.5, 10.0),
            (3.0, std::f64::consts::E),
        ] {
            let cfg = TsallisConfig::new(k, q_value)
                .unwrap()
                .with_metric(metric)
                .unwrap()
                .with_base(base)
                .unwrap();
            let mi = tsallis_mi(
                &[x.view(), y.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let want =
                TsallisMutualInformation2::<3, 2, 1>::new(&[x.clone(), y.clone()], k, q_value, 0.0)
                    .with_metric(metric)
                    .with_base(base);
            assert_close(
                mi.global,
                want.global_value(),
                &format!("Tsallis MI p={p} q={q_value}"),
            );

            let cmi = tsallis_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let want_cmi = TsallisConditionalMutualInformation::<2, 1, 1, 4, 3, 2>::new(
                &[x.clone(), y.clone()],
                &z,
                k,
                q_value,
                0.0,
            )
            .with_metric(metric)
            .with_base(base);
            assert_close(
                cmi.global,
                want_cmi.global_value(),
                &format!("Tsallis CMI p={p} q={q_value}"),
            );

            let cmi_multi_cond = tsallis_cmi(
                &[x.view(), y.view()],
                &[z.view(), z_extra.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let cond_join = concat_columns(&[&z, &z_extra]);
            let want_multi = TsallisConditionalMutualInformation::<2, 1, 3, 6, 5, 4>::new(
                &[x.clone(), y.clone()],
                &cond_join,
                k,
                q_value,
                0.0,
            )
            .with_metric(metric)
            .with_base(base);
            assert_close(
                cmi_multi_cond.global,
                want_multi.global_value(),
                &format!("Tsallis CMI multi-cond p={p} q={q_value}"),
            );
        }
    }

    // 3 and 6 variable MI blocks match the const-generic suites.
    let renyi3 = renyi_mi(
        &[x.view(), y.view(), v3.view()],
        &RenyiConfig::new(k, 0.75).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        renyi3.global,
        RenyiMutualInformation3::<6, 2, 1, 3>::new(
            &[x.clone(), y.clone(), v3.clone()],
            k,
            0.75,
            0.0,
        )
        .global_value(),
        "Renyi MI 3 vars",
    );
    let tsallis3 = tsallis_mi(
        &[x.view(), y.view(), v3.view()],
        &TsallisConfig::new(k, 0.75).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        tsallis3.global,
        TsallisMutualInformation3::<6, 2, 1, 3>::new(
            &[x.clone(), y.clone(), v3.clone()],
            k,
            0.75,
            0.0,
        )
        .global_value(),
        "Tsallis MI 3 vars",
    );

    let blocks: Vec<Array2<f64>> = (0..6)
        .map(|j| lcg_matrix(rows, 1, 200 + j as u64))
        .collect();
    let views: Vec<ArrayView2<'_, f64>> = blocks.iter().map(|b| b.view()).collect();
    let renyi6 = renyi_mi(
        &views,
        &RenyiConfig::new(k, 0.75).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        renyi6.global,
        RenyiMutualInformation6::<6, 1, 1, 1, 1, 1, 1>::new(&blocks, k, 0.75, 0.0).global_value(),
        "Renyi MI 6 vars",
    );
    let tsallis6 = tsallis_mi(
        &views,
        &TsallisConfig::new(k, 0.75).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        tsallis6.global,
        TsallisMutualInformation6::<6, 1, 1, 1, 1, 1, 1>::new(&blocks, k, 0.75, 0.0).global_value(),
        "Tsallis MI 6 vars",
    );
}

#[test]
fn runtime_handles_dimension_32_and_rejects_33_for_all_mi_cmi_families() {
    let rows = 22usize;
    let k = 2usize;
    let a = lcg_matrix(rows, 16, 173);
    let b = lcg_matrix(rows, 16, 179);
    let joined = concat_columns(&[&a, &b]);
    assert_eq!(joined.ncols(), MAX_DIMENSION);

    let ksg_res = ksg_mi(
        &[a.view(), b.view()],
        &KsgConfig::new(k).unwrap().with_minkowski_p(2.0).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    let ksg_want = KsgMutualInformation2::<32, 16, 16>::new(&[a.clone(), b.clone()], k, 0.0)
        .with_minkowski_p(2.0);
    assert_close(ksg_res.global, ksg_want.global_value(), "32D KSG MI");

    let renyi_res = renyi_mi(
        &[a.view(), b.view()],
        &RenyiConfig::new(k, 0.5).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        renyi_res.global,
        RenyiMutualInformation2::<32, 16, 16>::new(&[a.clone(), b.clone()], k, 0.5, 0.0)
            .global_value(),
        "32D Renyi MI",
    );

    let tsallis_res = tsallis_mi(
        &[a.view(), b.view()],
        &TsallisConfig::new(k, 0.5).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    assert_close(
        tsallis_res.global,
        TsallisMutualInformation2::<32, 16, 16>::new(&[a.clone(), b.clone()], k, 0.5, 0.0)
            .global_value(),
        "32D Tsallis MI",
    );

    // CMI: X=10, Y=10, Z=12 => total 32.
    let x = lcg_matrix(rows, 10, 181);
    let y = lcg_matrix(rows, 10, 191);
    let z = lcg_matrix(rows, 12, 193);
    let ksg_cmi_res = ksg_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &KsgConfig::new(k).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    let ksg_cmi_want = KsgConditionalMutualInformation::<10, 10, 12, 32, 22, 22>::new(
        &[x.clone(), y.clone()],
        &z,
        k,
        0.0,
    );
    assert_close(
        ksg_cmi_res.global,
        ksg_cmi_want.global_value(),
        "32D KSG CMI",
    );

    let renyi_cmi_res = renyi_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &RenyiConfig::new(k, 0.5).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    let renyi_cmi_want = RenyiConditionalMutualInformation::<10, 10, 12, 32, 22, 22>::new(
        &[x.clone(), y.clone()],
        &z,
        k,
        0.5,
        0.0,
    );
    assert_close(
        renyi_cmi_res.global,
        renyi_cmi_want.global_value(),
        "32D Renyi CMI",
    );

    let tsallis_cmi_res = tsallis_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &TsallisConfig::new(k, 0.5).unwrap(),
        OutputRequest::GlobalOnly,
        cpu(),
    )
    .unwrap();
    let tsallis_cmi_want = TsallisConditionalMutualInformation::<10, 10, 12, 32, 22, 22>::new(
        &[x.clone(), y.clone()],
        &z,
        k,
        0.5,
        0.0,
    );
    assert_close(
        tsallis_cmi_res.global,
        tsallis_cmi_want.global_value(),
        "32D Tsallis CMI",
    );

    let too_wide = lcg_matrix(rows, MAX_DIMENSION + 1, 197);
    assert!(matches!(
        ksg_mi(
            &[too_wide.view()],
            &KsgConfig::new(k).unwrap(),
            OutputRequest::GlobalOnly,
            cpu()
        ),
        Err(ExpfamError::TooFewVariables { .. })
    ));
    let wide_a = lcg_matrix(rows, 1, 199);
    let wide_b = lcg_matrix(rows, MAX_DIMENSION, 211);
    assert!(matches!(
        ksg_mi(
            &[wide_a.view(), wide_b.view()],
            &KsgConfig::new(k).unwrap(),
            OutputRequest::GlobalOnly,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        renyi_mi(
            &[wide_a.view(), wide_b.view()],
            &RenyiConfig::new(k, 0.5).unwrap(),
            OutputRequest::GlobalOnly,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        tsallis_mi(
            &[wide_a.view(), wide_b.view()],
            &TsallisConfig::new(k, 0.5).unwrap(),
            OutputRequest::GlobalOnly,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
}

// ---------------------------------------------------------------------------
// Local/global behavior, strided views, conditioning
// ---------------------------------------------------------------------------

#[test]
fn ksg_local_global_conventions_and_strided_views() {
    let (x, y, z) = fixture_xyz();
    let output = OutputRequest::LocalAndGlobal;
    let cfg = KsgConfig::new(2).unwrap();

    for (name, local_and_global, global_only) in [
        (
            "MI",
            ksg_mi(&[x.view(), y.view()], &cfg, output, cpu()).unwrap(),
            ksg_mi(
                &[x.view(), y.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap(),
        ),
        (
            "CMI",
            ksg_cmi(&[x.view(), y.view()], &[z.view()], &cfg, output, cpu()).unwrap(),
            ksg_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap(),
        ),
    ] {
        assert!(global_only.local.is_none(), "{name} global-only local");
        assert_eq!(
            local_and_global.global.to_bits(),
            global_only.global.to_bits(),
            "{name}: global-only must compute the same bits"
        );
        let local = local_and_global.local.as_ref().unwrap();
        assert_eq!(local.len(), x.nrows());
        assert_close(
            local.mean().unwrap(),
            local_and_global.global,
            &format!("{name} local mean"),
        );
    }

    // Strided / sliced views match an owned contiguous copy bit-for-bit.
    let joined = concat_columns(&[&x, &y]);
    let sliced = joined.slice(s![.., ..;2]);
    let materialized = sliced.to_owned();
    let sliced_res = ksg_mi(&[sliced, y.view()], &cfg, output, cpu()).unwrap();
    let direct_res = ksg_mi(&[materialized.view(), y.view()], &cfg, output, cpu()).unwrap();
    assert_eq!(sliced_res.global.to_bits(), direct_res.global.to_bits());
    assert_eq!(sliced_res.local, direct_res.local);
}

// ---------------------------------------------------------------------------
// Noise policy and ordering
// ---------------------------------------------------------------------------

#[test]
fn ksg_noise_zero_seeded_order_and_overflow() {
    let (x, y, z) = fixture_xyz();
    let output = OutputRequest::LocalAndGlobal;

    let zero = KsgConfig::new(2)
        .unwrap()
        .with_noise(0.0, Some(12345))
        .unwrap();
    let zero_mi = ksg_mi(&[x.view(), y.view()], &zero, output, cpu()).unwrap();
    let want = KsgMutualInformation2::<2, 1, 1>::new(&[x.clone(), y.clone()], 2, 0.0);
    assert_eq!(zero_mi.global.to_bits(), want.global_value().to_bits());
    assert_eq!(zero_mi.local, Some(want.local_values()));
    let no_seed = zero.clone().with_noise(0.0, None).unwrap();
    assert_eq!(
        zero_mi,
        ksg_mi(&[x.view(), y.view()], &no_seed, output, cpu()).unwrap()
    );

    let level = 0.03;
    let seed = 2026;
    let seeded = KsgConfig::new(2)
        .unwrap()
        .with_noise(level, Some(seed))
        .unwrap();
    let first = ksg_mi(&[x.view(), y.view()], &seeded, output, cpu()).unwrap();
    let second = ksg_mi(&[x.view(), y.view()], &seeded, output, cpu()).unwrap();
    assert_eq!(first, second, "same seed must reproduce bitwise");
    assert_ne!(first.global.to_bits(), zero_mi.global.to_bits());

    let other = seeded.clone().with_noise(level, Some(seed + 1)).unwrap();
    assert_ne!(
        ksg_mi(&[x.view(), y.view()], &other, output, cpu())
            .unwrap()
            .global
            .to_bits(),
        first.global.to_bits()
    );

    // Explicit pre-noise in block/row/column order with the same RNG must match
    // exactly: noise is applied once at measure entry, engine noise stays zero.
    let noisy = pre_noise_blocks(&[&x, &y], level, seed);
    let pre_res = ksg_mi(
        &[noisy[0].view(), noisy[1].view()],
        &KsgConfig::new(2).unwrap(),
        output,
        cpu(),
    )
    .unwrap();
    assert_eq!(first.global.to_bits(), pre_res.global.to_bits());
    assert_eq!(first.local, pre_res.local);

    // Swapping block order changes the deterministic noise assignment (and
    // therefore the estimate).
    let swapped = ksg_mi(&[y.view(), x.view()], &seeded, output, cpu()).unwrap();
    assert_ne!(first.global.to_bits(), swapped.global.to_bits());

    // Unseeded native noise still yields a finite result with the right shape.
    let unseeded = seeded.clone().with_noise(level, None).unwrap();
    let unseeded_res = ksg_mi(&[x.view(), y.view()], &unseeded, output, cpu()).unwrap();
    assert!(unseeded_res.global.is_finite());
    assert_eq!(unseeded_res.local.as_ref().unwrap().len(), x.nrows());

    // CMI applies noise to variable blocks first, then condition blocks.
    let cmi_seeded = ksg_cmi(&[x.view(), y.view()], &[z.view()], &seeded, output, cpu()).unwrap();
    let cmi_second = ksg_cmi(&[x.view(), y.view()], &[z.view()], &seeded, output, cpu()).unwrap();
    assert_eq!(cmi_seeded, cmi_second);
    let cmi_noisy = pre_noise_blocks(&[&x, &y, &z], level, seed);
    let cmi_pre = ksg_cmi(
        &[cmi_noisy[0].view(), cmi_noisy[1].view()],
        &[cmi_noisy[2].view()],
        &KsgConfig::new(2).unwrap(),
        output,
        cpu(),
    )
    .unwrap();
    assert_eq!(cmi_seeded.global.to_bits(), cmi_pre.global.to_bits());
    assert_eq!(cmi_seeded.local, cmi_pre.local);
    let cmi_zero = ksg_cmi(&[x.view(), y.view()], &[z.view()], &zero, output, cpu()).unwrap();
    assert_ne!(cmi_seeded.global.to_bits(), cmi_zero.global.to_bits());

    // Overflowing finite noise is rejected, never propagated.
    let huge = array![[f64::MAX], [f64::MAX]];
    let mut saw_overflow = false;
    for seed in 0..128u64 {
        let cfg = KsgConfig::new(1)
            .unwrap()
            .with_noise(f64::MAX, Some(seed))
            .unwrap();
        match ksg_mi(
            &[huge.view(), huge.view()],
            &cfg,
            OutputRequest::GlobalOnly,
            cpu(),
        ) {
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
// Workers and force_cpu
// ---------------------------------------------------------------------------

#[test]
fn worker_policies_are_equivalent_for_mi_cmi() {
    let x = lcg_matrix(30, 2, 223);
    let y = lcg_matrix(30, 1, 227);
    let z = lcg_matrix(30, 1, 229);
    let ksg = KsgConfig::new(3).unwrap().with_minkowski_p(1.5).unwrap();
    let renyi = RenyiConfig::new(3, 0.5).unwrap();
    let tsallis = TsallisConfig::new(3, 1.5).unwrap();

    let policies = [
        WorkerPolicy::Default,
        WorkerPolicy::Serial,
        WorkerPolicy::Threads(1),
        WorkerPolicy::Threads(2),
    ];
    let baseline_ksg_mi = ksg_mi(
        &[x.view(), y.view()],
        &ksg,
        OutputRequest::LocalAndGlobal,
        policies[0],
    )
    .unwrap();
    let baseline_ksg_cmi = ksg_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &ksg,
        OutputRequest::LocalAndGlobal,
        policies[0],
    )
    .unwrap();
    let baseline_renyi_mi = renyi_mi(
        &[x.view(), y.view()],
        &renyi,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();
    let baseline_renyi_cmi = renyi_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &renyi,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();
    let baseline_tsallis_mi = tsallis_mi(
        &[x.view(), y.view()],
        &tsallis,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();
    let baseline_tsallis_cmi = tsallis_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &tsallis,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();

    for policy in policies {
        assert_eq!(
            ksg_mi(
                &[x.view(), y.view()],
                &ksg,
                OutputRequest::LocalAndGlobal,
                policy
            )
            .unwrap(),
            baseline_ksg_mi,
            "KSG MI {policy:?}"
        );
        assert_eq!(
            ksg_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &ksg,
                OutputRequest::LocalAndGlobal,
                policy
            )
            .unwrap(),
            baseline_ksg_cmi,
            "KSG CMI {policy:?}"
        );
        assert_eq!(
            renyi_mi(
                &[x.view(), y.view()],
                &renyi,
                OutputRequest::GlobalOnly,
                policy
            )
            .unwrap(),
            baseline_renyi_mi,
            "Renyi MI {policy:?}"
        );
        assert_eq!(
            renyi_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &renyi,
                OutputRequest::GlobalOnly,
                policy
            )
            .unwrap(),
            baseline_renyi_cmi,
            "Renyi CMI {policy:?}"
        );
        assert_eq!(
            tsallis_mi(
                &[x.view(), y.view()],
                &tsallis,
                OutputRequest::GlobalOnly,
                policy
            )
            .unwrap(),
            baseline_tsallis_mi,
            "Tsallis MI {policy:?}"
        );
        assert_eq!(
            tsallis_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &tsallis,
                OutputRequest::GlobalOnly,
                policy
            )
            .unwrap(),
            baseline_tsallis_cmi,
            "Tsallis CMI {policy:?}"
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn ksg_mi_cmi_parallel_paths_match_serial_bits() {
    use rayon::ThreadPoolBuilder;

    let n = 600usize;
    let x = lcg_matrix(n, 2, 233);
    let y = lcg_matrix(n, 1, 239);
    let z = lcg_matrix(n, 1, 241);
    let ksg = KsgConfig::new(3).unwrap().with_minkowski_p(2.0).unwrap();

    let run = |policy: WorkerPolicy| {
        (
            ksg_mi(
                &[x.view(), y.view()],
                &ksg,
                OutputRequest::LocalAndGlobal,
                policy,
            )
            .unwrap(),
            ksg_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &ksg,
                OutputRequest::LocalAndGlobal,
                policy,
            )
            .unwrap(),
        )
    };
    let serial = run(WorkerPolicy::Serial);
    let threads = ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| run(WorkerPolicy::Threads(2)));
    assert_eq!(serial.0.global.to_bits(), threads.0.global.to_bits());
    assert_eq!(serial.0.local, threads.0.local);
    assert_eq!(serial.1.global.to_bits(), threads.1.global.to_bits());
    assert_eq!(serial.1.local, threads.1.local);
}

#[cfg(feature = "parallel")]
#[test]
fn ksg_general_metric_multi_variable_parallel_matches_serial_bits() {
    use rayon::ThreadPoolBuilder;

    let n = 600usize;
    let x = lcg_matrix(n, 2, 271);
    let y = lcg_matrix(n, 1, 277);
    let w = lcg_matrix(n, 1, 281);
    let z1 = lcg_matrix(n, 1, 283);
    let z2 = lcg_matrix(n, 1, 293);
    // General metric p=1.5 exercises the RuntimeKdTree joint-radius path and
    // general marginal scan; 3-variable MI and two-condition CMI cover the
    // arbitrary-variable and multi-condition parallel loops.
    let ksg = KsgConfig::new(3).unwrap().with_minkowski_p(1.5).unwrap();

    let run = |policy: WorkerPolicy| {
        (
            ksg_mi(
                &[x.view(), y.view(), w.view()],
                &ksg,
                OutputRequest::LocalAndGlobal,
                policy,
            )
            .unwrap(),
            ksg_cmi(
                &[x.view(), y.view()],
                &[z1.view(), z2.view()],
                &ksg,
                OutputRequest::LocalAndGlobal,
                policy,
            )
            .unwrap(),
        )
    };
    let serial = run(WorkerPolicy::Serial);
    let threads = ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| run(WorkerPolicy::Threads(2)));
    assert_eq!(serial.0.global.to_bits(), threads.0.global.to_bits());
    assert_eq!(serial.0.local, threads.0.local);
    assert_eq!(serial.1.global.to_bits(), threads.1.global.to_bits());
    assert_eq!(serial.1.local, threads.1.local);
}

#[test]
fn force_cpu_is_accepted_and_consistent_for_mi_cmi_families() {
    let x = lcg_matrix(32, 2, 251);
    let y = lcg_matrix(32, 1, 257);
    let z = lcg_matrix(32, 1, 263);

    let ksg_cpu = KsgConfig::new(3)
        .unwrap()
        .with_minkowski_p(1.5)
        .unwrap()
        .with_force_cpu(true);
    assert!(ksg_cpu.force_cpu);
    let ksg_other = ksg_cpu.clone().with_force_cpu(false);
    assert_eq!(
        ksg_mi(
            &[x.view(), y.view()],
            &ksg_cpu,
            OutputRequest::LocalAndGlobal,
            cpu()
        )
        .unwrap(),
        ksg_mi(
            &[x.view(), y.view()],
            &ksg_other,
            OutputRequest::LocalAndGlobal,
            cpu()
        )
        .unwrap()
    );
    assert_eq!(
        ksg_cmi(
            &[x.view(), y.view()],
            &[z.view()],
            &ksg_cpu,
            OutputRequest::LocalAndGlobal,
            cpu()
        )
        .unwrap(),
        ksg_cmi(
            &[x.view(), y.view()],
            &[z.view()],
            &ksg_other,
            OutputRequest::LocalAndGlobal,
            cpu()
        )
        .unwrap()
    );

    for p in METRICS {
        let renyi_cpu = RenyiConfig::new(3, 0.5)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_force_cpu(true);
        let renyi_gpu = renyi_cpu.clone().with_force_cpu(false);
        assert_eq!(
            renyi_mi(
                &[x.view(), y.view()],
                &renyi_cpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits(),
            renyi_mi(
                &[x.view(), y.view()],
                &renyi_gpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits()
        );
        assert_eq!(
            renyi_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &renyi_cpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits(),
            renyi_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &renyi_gpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits()
        );

        let tsallis_cpu = TsallisConfig::new(3, 0.5)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_force_cpu(true);
        let tsallis_gpu = tsallis_cpu.clone().with_force_cpu(false);
        assert_eq!(
            tsallis_mi(
                &[x.view(), y.view()],
                &tsallis_cpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits(),
            tsallis_mi(
                &[x.view(), y.view()],
                &tsallis_gpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits()
        );
        assert_eq!(
            tsallis_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &tsallis_cpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits(),
            tsallis_cmi(
                &[x.view(), y.view()],
                &[z.view()],
                &tsallis_gpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits()
        );
    }
}

#[test]
fn tsallis_q1_matches_renyi_alpha1_and_base_scaling() {
    let (x, y, z) = fixture_xyz();
    let global = OutputRequest::GlobalOnly;
    let renyi = renyi_mi(
        &[x.view(), y.view()],
        &RenyiConfig::new(2, 1.0).unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let tsallis = tsallis_mi(
        &[x.view(), y.view()],
        &TsallisConfig::new(2, 1.0).unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_close(tsallis, renyi, "Tsallis q=1 vs Renyi alpha=1 MI");

    for base in [2.0, 10.0] {
        let renyi = renyi_mi(
            &[x.view(), y.view()],
            &RenyiConfig::new(2, 1.0).unwrap().with_base(base).unwrap(),
            global,
            cpu(),
        )
        .unwrap()
        .global;
        let tsallis = tsallis_mi(
            &[x.view(), y.view()],
            &TsallisConfig::new(2, 1.0).unwrap().with_base(base).unwrap(),
            global,
            cpu(),
        )
        .unwrap()
        .global;
        assert_close(
            tsallis,
            renyi,
            &format!("Tsallis q=1 vs Renyi alpha=1 MI base={base}"),
        );
        assert_close(
            renyi,
            renyi_mi(
                &[x.view(), y.view()],
                &RenyiConfig::new(2, 1.0).unwrap(),
                global,
                cpu(),
            )
            .unwrap()
            .global
                / base.ln(),
            &format!("Renyi Shannon branch base={base}"),
        );
    }

    let cmi_renyi = renyi_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &RenyiConfig::new(2, 1.0).unwrap().with_base(2.0).unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let cmi_tsallis = tsallis_cmi(
        &[x.view(), y.view()],
        &[z.view()],
        &TsallisConfig::new(2, 1.0).unwrap().with_base(2.0).unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_close(cmi_tsallis, cmi_renyi, "Tsallis q=1 vs Renyi alpha=1 CMI");
}

struct GeneralizedCmiFixture {
    x1: Array2<f64>,
    x2: Array2<f64>,
    x3: Array2<f64>,
    c1: Array2<f64>,
    c2: Array2<f64>,
}

fn generalized_cmi_fixture() -> GeneralizedCmiFixture {
    let rows = 14usize;
    let x1 = Array2::from_shape_fn((rows, 2), |(i, j)| {
        (((i * 7 + j * 5 + 1) % 13) as f64) / 3.0
    });
    let x2 = Array2::from_shape_fn((rows, 1), |(i, _)| {
        (((i * 3 + i * i + 2) % 11) as f64) / 2.0
    });
    let x3 = Array2::from_shape_fn((rows, 2), |(i, j)| {
        (((i * 5 + j * 2 + 3) % 17) as f64) / 4.0
    });
    let c1 = Array2::from_shape_fn((rows, 1), |(i, _)| (((i * 2 + 4) % 9) as f64) / 3.0);
    let c2 = Array2::from_shape_fn((rows, 2), |(i, j)| {
        (((i * 4 + j * 7 + 1) % 15) as f64) / 5.0
    });
    GeneralizedCmiFixture { x1, x2, x3, c1, c2 }
}

fn renyi_cmi_formula(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    config: &RenyiConfig,
) -> f64 {
    let mut marginal_sum = 0.0;
    for variable in variables {
        let mut space = Vec::with_capacity(1 + condition.len());
        space.push(*variable);
        space.extend_from_slice(condition);
        marginal_sum += renyi_entropy(&space, config, OutputRequest::GlobalOnly, cpu())
            .unwrap()
            .global;
    }
    let mut joint = Vec::with_capacity(variables.len() + condition.len());
    joint.extend_from_slice(variables);
    joint.extend_from_slice(condition);
    let h_joint = renyi_entropy(&joint, config, OutputRequest::GlobalOnly, cpu())
        .unwrap()
        .global;
    let h_cond = renyi_entropy(condition, config, OutputRequest::GlobalOnly, cpu())
        .unwrap()
        .global;
    marginal_sum - h_joint - h_cond
}

fn tsallis_cmi_formula(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    config: &TsallisConfig,
) -> f64 {
    let mut marginal_sum = 0.0;
    for variable in variables {
        let mut space = Vec::with_capacity(1 + condition.len());
        space.push(*variable);
        space.extend_from_slice(condition);
        marginal_sum += tsallis_entropy(&space, config, OutputRequest::GlobalOnly, cpu())
            .unwrap()
            .global;
    }
    let mut joint = Vec::with_capacity(variables.len() + condition.len());
    joint.extend_from_slice(variables);
    joint.extend_from_slice(condition);
    let h_joint = tsallis_entropy(&joint, config, OutputRequest::GlobalOnly, cpu())
        .unwrap()
        .global;
    let h_cond = tsallis_entropy(condition, config, OutputRequest::GlobalOnly, cpu())
        .unwrap()
        .global;
    marginal_sum - h_joint - h_cond
}

#[test]
fn generalized_renyi_tsallis_cmi_matches_python_fixtures_and_formula() {
    let GeneralizedCmiFixture { x1, x2, x3, c1, c2 } = generalized_cmi_fixture();
    let variables = [x1.view(), x2.view(), x3.view()];
    let condition = [c1.view(), c2.view()];
    let global = OutputRequest::GlobalOnly;

    for (alpha, expected) in [
        (0.5, 2.7477890922548602),
        (1.0, 1.9300823725546965),
        (2.0, 0.6731136397285473),
    ] {
        let cfg = RenyiConfig::new(2, alpha).unwrap();
        let got = renyi_cmi(&variables, &condition, &cfg, global, cpu())
            .unwrap()
            .global;
        assert_close(
            got,
            expected,
            &format!("3-variable Renyi CMI Python fixture alpha={alpha}"),
        );
        assert_close(
            got,
            renyi_cmi_formula(&variables, &condition, &cfg),
            "3-variable Renyi CMI formula",
        );
    }
    for (q_value, expected) in [
        (0.5, -1503.9219931601015),
        (1.0, 1.9300823725546965),
        (2.0, 1.060082109014644),
    ] {
        let cfg = TsallisConfig::new(2, q_value).unwrap();
        let got = tsallis_cmi(&variables, &condition, &cfg, global, cpu())
            .unwrap()
            .global;
        assert_close(
            got,
            expected,
            &format!("3-variable Tsallis CMI Python fixture q={q_value}"),
        );
        assert_close(
            got,
            tsallis_cmi_formula(&variables, &condition, &cfg),
            "3-variable Tsallis CMI formula",
        );
    }

    let two_variables = [x1.view(), x2.view()];
    let renyi_two = renyi_cmi(
        &two_variables,
        &condition,
        &RenyiConfig::new(2, 0.5).unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_close(
        renyi_two,
        -0.3477291869618715,
        "2-variable 2D Renyi CMI fixture",
    );
    let tsallis_two = tsallis_cmi(
        &two_variables,
        &condition,
        &TsallisConfig::new(2, 0.5).unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_close(
        tsallis_two,
        -132.7868712654269,
        "2-variable 2D Tsallis CMI fixture",
    );

    let x4 = lcg_matrix(14, 1, 607);
    let four_variables = [x1.view(), x2.view(), x3.view(), x4.view()];
    let renyi_cfg = RenyiConfig::new(2, 0.75).unwrap();
    let renyi_four = renyi_cmi(&four_variables, &condition, &renyi_cfg, global, cpu())
        .unwrap()
        .global;
    assert_close(
        renyi_four,
        renyi_cmi_formula(&four_variables, &condition, &renyi_cfg),
        "4-variable Renyi CMI formula",
    );
    let tsallis_cfg = TsallisConfig::new(2, 0.75).unwrap();
    let tsallis_four = tsallis_cmi(&four_variables, &condition, &tsallis_cfg, global, cpu())
        .unwrap()
        .global;
    assert_close(
        tsallis_four,
        tsallis_cmi_formula(&four_variables, &condition, &tsallis_cfg),
        "4-variable Tsallis CMI formula",
    );
}

#[test]
fn generalized_renyi_tsallis_cmi_handles_dimension_32_boundary() {
    let rows = 14usize;
    let global = OutputRequest::GlobalOnly;
    let x1 = lcg_matrix(rows, 10, 617);
    let x2 = lcg_matrix(rows, 8, 619);
    let x3 = lcg_matrix(rows, 6, 631);
    let z1 = lcg_matrix(rows, 5, 641);
    let z2 = lcg_matrix(rows, 3, 643);
    let variables = [x1.view(), x2.view(), x3.view()];
    let condition = [z1.view(), z2.view()];
    assert_eq!(10 + 8 + 6 + 5 + 3, 32);

    let renyi_cfg = RenyiConfig::new(2, 0.75).unwrap();
    let renyi_32 = renyi_cmi(&variables, &condition, &renyi_cfg, global, cpu())
        .unwrap()
        .global;
    assert_close(
        renyi_32,
        renyi_cmi_formula(&variables, &condition, &renyi_cfg),
        "32D generalized Renyi CMI",
    );
    let tsallis_cfg = TsallisConfig::new(2, 1.5).unwrap();
    let tsallis_32 = tsallis_cmi(&variables, &condition, &tsallis_cfg, global, cpu())
        .unwrap()
        .global;
    assert_close(
        tsallis_32,
        tsallis_cmi_formula(&variables, &condition, &tsallis_cfg),
        "32D generalized Tsallis CMI",
    );

    let extra = lcg_matrix(rows, 1, 647);
    let too_many_conditions = [z1.view(), z2.view(), extra.view()];
    assert!(matches!(
        renyi_cmi(&variables, &too_many_conditions, &renyi_cfg, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        tsallis_cmi(
            &variables,
            &too_many_conditions,
            &tsallis_cfg,
            global,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
}

#[test]
fn renyi_tsallis_mi_cmi_noise_zero_seeded_and_pre_noise_order() {
    let x = lcg_matrix(30, 2, 641);
    let y = lcg_matrix(30, 1, 643);
    let w = lcg_matrix(30, 2, 647);
    let z1 = lcg_matrix(30, 2, 653);
    let z2 = lcg_matrix(30, 1, 659);
    let level = 0.025;
    let seed = 2027;
    let global = OutputRequest::GlobalOnly;
    let vars = [x.view(), y.view(), w.view()];
    let cond = [z1.view(), z2.view()];

    let pre_mi = pre_noise_blocks(&[&x, &y, &w], level, seed);
    let pre_mi_views = views(&pre_mi);
    let pre_mi_swapped = pre_noise_blocks(&[&w, &y, &x], level, seed);
    let pre_mi_swapped_views = views(&pre_mi_swapped);
    let pre_cmi = pre_noise_blocks(&[&x, &y, &w, &z1, &z2], level, seed);
    let pre_cmi_views = views(&pre_cmi);
    let pre_cmi_swapped_cond = pre_noise_blocks(&[&x, &y, &w, &z2, &z1], level, seed);
    let pre_cmi_swapped_cond_views = views(&pre_cmi_swapped_cond);
    let pre_two = pre_noise_blocks(&[&x, &y, &z1, &z2], level, seed);
    let pre_two_views = views(&pre_two);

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

    let renyi_pre_mi = assert_seeded_noise_contract(
        "Renyi MI",
        &renyi_variants,
        |cfg| renyi_mi(&vars, cfg, global, cpu()).unwrap().global,
        || {
            renyi_mi(&pre_mi_views, &renyi_default, global, cpu())
                .unwrap()
                .global
        },
    );
    let renyi_pre_mi_swapped = renyi_mi(&pre_mi_swapped_views, &renyi_default, global, cpu())
        .unwrap()
        .global;
    let renyi_seeded_mi_swapped = renyi_mi(
        &[w.view(), y.view(), x.view()],
        &renyi_seeded,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_eq!(
        renyi_seeded_mi_swapped.to_bits(),
        renyi_pre_mi_swapped.to_bits()
    );
    assert_ne!(renyi_pre_mi_swapped.to_bits(), renyi_pre_mi.to_bits());

    let renyi_pre_cmi = assert_seeded_noise_contract(
        "Renyi CMI",
        &renyi_variants,
        |cfg| renyi_cmi(&vars, &cond, cfg, global, cpu()).unwrap().global,
        || {
            renyi_cmi(
                &pre_cmi_views[..3],
                &pre_cmi_views[3..],
                &renyi_default,
                global,
                cpu(),
            )
            .unwrap()
            .global
        },
    );
    let renyi_pre_cmi_swapped_cond = renyi_cmi(
        &pre_cmi_swapped_cond_views[..3],
        &pre_cmi_swapped_cond_views[3..],
        &renyi_default,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let renyi_seeded_cmi_swapped_cond =
        renyi_cmi(&vars, &[z2.view(), z1.view()], &renyi_seeded, global, cpu())
            .unwrap()
            .global;
    assert_eq!(
        renyi_seeded_cmi_swapped_cond.to_bits(),
        renyi_pre_cmi_swapped_cond.to_bits()
    );
    assert_ne!(
        renyi_pre_cmi_swapped_cond.to_bits(),
        renyi_pre_cmi.to_bits()
    );
    let renyi_pre_two = renyi_cmi(
        &pre_two_views[..2],
        &pre_two_views[2..],
        &renyi_default,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let renyi_seeded_two = renyi_cmi(&[x.view(), y.view()], &cond, &renyi_seeded, global, cpu())
        .unwrap()
        .global;
    assert_eq!(renyi_seeded_two.to_bits(), renyi_pre_two.to_bits());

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

    let tsallis_pre_mi = assert_seeded_noise_contract(
        "Tsallis MI",
        &tsallis_variants,
        |cfg| tsallis_mi(&vars, cfg, global, cpu()).unwrap().global,
        || {
            tsallis_mi(&pre_mi_views, &tsallis_default, global, cpu())
                .unwrap()
                .global
        },
    );
    let tsallis_pre_mi_swapped = tsallis_mi(&pre_mi_swapped_views, &tsallis_default, global, cpu())
        .unwrap()
        .global;
    let tsallis_seeded_mi_swapped = tsallis_mi(
        &[w.view(), y.view(), x.view()],
        &tsallis_seeded,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_eq!(
        tsallis_seeded_mi_swapped.to_bits(),
        tsallis_pre_mi_swapped.to_bits()
    );
    assert_ne!(tsallis_pre_mi_swapped.to_bits(), tsallis_pre_mi.to_bits());

    let tsallis_pre_cmi = assert_seeded_noise_contract(
        "Tsallis CMI",
        &tsallis_variants,
        |cfg| {
            tsallis_cmi(&vars, &cond, cfg, global, cpu())
                .unwrap()
                .global
        },
        || {
            tsallis_cmi(
                &pre_cmi_views[..3],
                &pre_cmi_views[3..],
                &tsallis_default,
                global,
                cpu(),
            )
            .unwrap()
            .global
        },
    );
    let tsallis_pre_cmi_swapped_cond = tsallis_cmi(
        &pre_cmi_swapped_cond_views[..3],
        &pre_cmi_swapped_cond_views[3..],
        &tsallis_default,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let tsallis_seeded_cmi_swapped_cond = tsallis_cmi(
        &vars,
        &[z2.view(), z1.view()],
        &tsallis_seeded,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_eq!(
        tsallis_seeded_cmi_swapped_cond.to_bits(),
        tsallis_pre_cmi_swapped_cond.to_bits()
    );
    assert_ne!(
        tsallis_pre_cmi_swapped_cond.to_bits(),
        tsallis_pre_cmi.to_bits()
    );
    let tsallis_pre_two = tsallis_cmi(
        &pre_two_views[..2],
        &pre_two_views[2..],
        &tsallis_default,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let tsallis_seeded_two =
        tsallis_cmi(&[x.view(), y.view()], &cond, &tsallis_seeded, global, cpu())
            .unwrap()
            .global;
    assert_eq!(tsallis_seeded_two.to_bits(), tsallis_pre_two.to_bits());
}

#[test]
fn renyi_tsallis_mi_cmi_noise_overflow_metrics_workers_and_force_cpu() {
    let global = OutputRequest::GlobalOnly;
    let huge = Array2::from_elem((4, 1), f64::MAX);
    assert_noise_overflow(
        "Renyi MI",
        |seed| {
            RenyiConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| renyi_mi(&[huge.view(), huge.view()], cfg, global, cpu()).map(|result| result.global),
    );
    assert_noise_overflow(
        "Renyi CMI",
        |seed| {
            RenyiConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| {
            renyi_cmi(
                &[huge.view(), huge.view()],
                &[huge.view()],
                cfg,
                global,
                cpu(),
            )
            .map(|result| result.global)
        },
    );
    assert_noise_overflow(
        "Tsallis MI",
        |seed| {
            TsallisConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| {
            tsallis_mi(&[huge.view(), huge.view()], cfg, global, cpu()).map(|result| result.global)
        },
    );
    assert_noise_overflow(
        "Tsallis CMI",
        |seed| {
            TsallisConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| {
            tsallis_cmi(
                &[huge.view(), huge.view()],
                &[huge.view()],
                cfg,
                global,
                cpu(),
            )
            .map(|result| result.global)
        },
    );

    let x = lcg_matrix(24, 2, 661);
    let y = lcg_matrix(24, 1, 673);
    let w = lcg_matrix(24, 1, 677);
    let z1 = lcg_matrix(24, 2, 683);
    let z2 = lcg_matrix(24, 1, 691);
    let vars = [x.view(), y.view(), w.view()];
    let cond = [z1.view(), z2.view()];
    let level = 0.02;
    let seed = 88;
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
            renyi_mi(&vars, cfg, global, policy).unwrap().global
        });
        assert_policy_and_alt_bits_equal(&renyi_primary, &renyi_alt, |cfg, policy| {
            renyi_cmi(&vars, &cond, cfg, global, policy).unwrap().global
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
            tsallis_mi(&vars, cfg, global, policy).unwrap().global
        });
        assert_policy_and_alt_bits_equal(&tsallis_primary, &tsallis_alt, |cfg, policy| {
            tsallis_cmi(&vars, &cond, cfg, global, policy)
                .unwrap()
                .global
        });
    }

    let mut bad_renyi = RenyiConfig::new(2, 0.5).unwrap();
    bad_renyi.noise.level = -0.1;
    assert!(matches!(
        renyi_mi(&[x.view(), y.view()], &bad_renyi, global, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    assert!(matches!(
        renyi_cmi(
            &[x.view(), y.view()],
            &[z1.view()],
            &bad_renyi,
            global,
            cpu()
        ),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    let mut bad_tsallis = TsallisConfig::new(2, 0.5).unwrap();
    bad_tsallis.noise.level = f64::INFINITY;
    assert!(matches!(
        tsallis_mi(&[x.view(), y.view()], &bad_tsallis, global, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    assert!(matches!(
        tsallis_cmi(
            &[x.view(), y.view()],
            &[z1.view()],
            &bad_tsallis,
            global,
            cpu()
        ),
        Err(ExpfamError::InvalidNoise { .. })
    ));
}

// ---------------------------------------------------------------------------
// KSG zero-radius / coincident-point parity
// ---------------------------------------------------------------------------

const ZERO_RADIUS_METRICS: [(f64, f64, f64); 17] = [
    (1.0, 3.7178571428571425, 1.0),
    (1.5, 3.7178571428571425, 1.0),
    (2.0, 0.05119047619047645, -0.8333333333333331),
    (2.0000000000000004, 3.7178571428571425, 1.0),
    (2.01, 3.7178571428571425, 1.0),
    (2.5, 3.7178571428571425, 1.0),
    (3.0, 0.05119047619047645, -0.8333333333333331),
    (3.01, 3.7178571428571425, 1.0),
    (3.5, 3.7178571428571425, 1.0),
    (4.0, 0.05119047619047645, -0.8333333333333331),
    (4.5, 3.7178571428571425, 1.0),
    (5.0, 0.05119047619047645, -0.8333333333333331),
    (6.0, 0.05119047619047645, -0.8333333333333331),
    (7.0, 0.05119047619047645, -0.8333333333333331),
    (10.0, 0.05119047619047645, -0.8333333333333331),
    (100.0, 0.05119047619047645, -0.8333333333333331),
    (f64::INFINITY, 3.7178571428571425, 1.0),
];

const MIXED_ROW_GROUPS: [usize; 8] = [0, 0, 0, 1, 1, 1, 2, 3];

const MIXED_TYPE1_GLOBAL: [(f64, f64, f64); 12] = [
    (1.0, 3.26875, 1.0),
    (1.5, 3.26875, 1.0),
    (2.0, -0.2833333333333331, -0.3749999999999999),
    (2.0000000000000004, 3.26875, 1.0),
    (2.5, 3.26875, 1.0),
    (3.0, -0.2833333333333331, -0.3749999999999999),
    (4.0, -0.2833333333333331, -0.3749999999999999),
    (5.0, -0.5124999999999997, -0.6041666666666665),
    (7.0, -0.2833333333333331, -0.3749999999999999),
    (10.0, -0.5124999999999997, -0.6041666666666665),
    (100.0, -0.2833333333333331, -0.3749999999999999),
    (f64::INFINITY, 3.26875, 1.0),
];

const MIXED_TYPE2_GLOBAL: [(f64, f64, f64); 12] = [
    (1.0, -0.5437499999999998, -0.9883928571428571),
    (1.5, -0.5437499999999998, -0.9883928571428571),
    (2.0, -0.5437499999999998, -0.9883928571428571),
    (2.0000000000000004, -0.5437499999999998, -0.9883928571428571),
    (2.5, -0.5437499999999998, -0.9883928571428571),
    (3.0, -0.3145833333333332, -0.7592261904761904),
    (4.0, -0.5437499999999998, -0.9883928571428571),
    (5.0, -0.5437499999999998, -0.9883928571428571),
    (7.0, -0.3145833333333332, -0.7592261904761904),
    (10.0, -0.5437499999999998, -0.9883928571428571),
    (100.0, -0.5437499999999998, -0.9883928571428571),
    (f64::INFINITY, -0.5437499999999998, -1.0833333333333333),
];

#[rustfmt::skip]
const NC_MI: [f64; 4] = [3.5928571428571425, 3.5928571428571425, 3.5928571428571425, 1.0];
#[rustfmt::skip]
const NC_CMI: [f64; 4] = [1.0, 1.0, 1.0, 0.9999999999999999];
#[rustfmt::skip]
const INT_MI: [f64; 4] = [-0.5738095238095235, -0.32380952380952355, -0.5738095238095235, 1.0];
#[rustfmt::skip]
const INT_CMI: [f64; 4] = [-0.8333333333333331, -0.8333333333333331, 1.0, 0.9999999999999999];
#[rustfmt::skip]
const T2_P2_MI: [f64; 4] = [-0.5738095238095235, -0.2404761904761905, -0.5738095238095235, -1.333333333333333];
#[rustfmt::skip]
const T2_P2_CMI: [f64; 4] = [-1.0, -1.0, -0.5738095238095237, -1.333333333333333];
#[rustfmt::skip]
const T2_INF_CMI: [f64; 4] = [-1.0, -1.0, -1.333333333333333, -1.333333333333333];

type MixedMi = KsgMutualInformation2<3, 2, 1>;
type MixedCmi = KsgConditionalMutualInformation<2, 1, 2, 5, 4, 3>;
type ReviewerCmi = KsgConditionalMutualInformation<1, 1, 1, 3, 2, 2>;
type MixedLocalFixture = (KsgType, f64, f64, &'static [f64; 4], f64, &'static [f64; 4]);
#[rustfmt::skip]
const MIXED_LOCAL_FIXTURES: [MixedLocalFixture; 6] = [
    (KsgType::Type1, 1.5, 3.26875, &NC_MI, 1.0, &NC_CMI),
    (KsgType::Type1, 2.0, -0.2833333333333331, &INT_MI, -0.3749999999999999, &INT_CMI),
    (KsgType::Type1, 4.0, -0.2833333333333331, &INT_MI, -0.3749999999999999, &INT_CMI),
    (KsgType::Type1, f64::INFINITY, 3.26875, &NC_MI, 1.0, &NC_CMI),
    (KsgType::Type2, 2.0, -0.5437499999999998, &T2_P2_MI, -0.9883928571428571, &T2_P2_CMI),
    (KsgType::Type2, f64::INFINITY, -0.5437499999999998, &T2_P2_MI, -1.0833333333333333, &T2_INF_CMI),
];

fn zero_radius_reviewer_blocks() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let x =
        Array2::from_shape_vec((9, 1), vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]).unwrap();
    (x.clone(), x.clone(), x)
}

fn zero_radius_mixed_blocks() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let x = Array2::from_shape_vec(
        (8, 2),
        vec![
            1., 1., 1., 1., 1., 1., 2., 2., 2., 2., 2., 2., 1., 1., 2., 2.,
        ],
    )
    .unwrap();
    let y = Array2::from_shape_vec((8, 1), vec![10., 10., 10., 20., 20., 20., 10., 25.]).unwrap();
    let z = Array2::from_shape_vec(
        (8, 2),
        vec![
            1., 1., 1., 1., 1., 1., 2., 2., 2., 2., 2., 2., 1., 2., 2., 2.,
        ],
    )
    .unwrap();
    (x, y, z)
}

fn zero_radius_config(ksg_type: KsgType, metric: MinkowskiP) -> KsgConfig {
    KsgConfig::new(2)
        .unwrap()
        .with_type(ksg_type)
        .with_metric(metric)
        .unwrap()
}

fn check_scalar(global: f64, local: &Array1<f64>, expected: f64, tag: &str) {
    assert_close(global, expected, tag);
    assert_locals_close(local, &vec![expected; local.len()], tag);
}

#[allow(clippy::too_many_arguments)]
fn assert_zero_radius_scalar(
    x: &Array2<f64>,
    y: &Array2<f64>,
    z: &Array2<f64>,
    ksg_type: KsgType,
    metric: MinkowskiP,
    mi_expected: f64,
    cmi_expected: f64,
    tag: &str,
) {
    let cfg = zero_radius_config(ksg_type, metric);
    let output = OutputRequest::LocalAndGlobal;
    let mi = ksg_mi(&[x.view(), y.view()], &cfg, output, cpu()).unwrap();
    check_scalar(mi.global, mi.local.as_ref().unwrap(), mi_expected, tag);
    let const_mi = KsgMutualInformation2::<2, 1, 1>::new(&[x.clone(), y.clone()], 2, 0.0)
        .with_type(ksg_type)
        .with_metric(metric);
    check_scalar(
        const_mi.global_value(),
        &const_mi.local_values(),
        mi_expected,
        tag,
    );
    let cmi = ksg_cmi(&[x.view(), y.view()], &[z.view()], &cfg, output, cpu()).unwrap();
    check_scalar(cmi.global, cmi.local.as_ref().unwrap(), cmi_expected, tag);
    let const_cmi = ReviewerCmi::new(&[x.clone(), y.clone()], z, 2, 0.0)
        .with_type(ksg_type)
        .with_metric(metric);
    check_scalar(
        const_cmi.global_value(),
        &const_cmi.local_values(),
        cmi_expected,
        tag,
    );
}

fn mixed_grouped_locals(groups: &[f64; 4]) -> [f64; 8] {
    MIXED_ROW_GROUPS.map(|group| groups[group])
}

#[test]
fn ksg_type1_zero_radius_reviewer_duplicates_match_python() {
    let (x, y, z) = zero_radius_reviewer_blocks();
    for &(p, mi_expected, cmi_expected) in &ZERO_RADIUS_METRICS {
        let metric = MinkowskiP::try_new(p).unwrap();
        let tag = format!("zero-radius p={p}");
        assert_zero_radius_scalar(
            &x,
            &y,
            &z,
            KsgType::Type1,
            metric,
            mi_expected,
            cmi_expected,
            &tag,
        );
    }
}

#[test]
fn ksg_type2_zero_radius_duplicates_stay_unchanged() {
    let (x, y, z) = zero_radius_reviewer_blocks();
    for &(p, _, _) in &MIXED_TYPE1_GLOBAL {
        let metric = MinkowskiP::try_new(p).unwrap();
        let tag = format!("Type II zero-radius p={p}");
        assert_zero_radius_scalar(
            &x,
            &y,
            &z,
            KsgType::Type2,
            metric,
            0.21785714285714253,
            -1.0,
            &tag,
        );
    }
}

#[test]
fn ksg_zero_radius_mixed_duplicate_groups_match_python() {
    let (x, y, z) = zero_radius_mixed_blocks();
    let z0 = z.slice(s![.., 0..1]).to_owned();
    let z1 = z.slice(s![.., 1..2]).to_owned();
    let cond = [z0.view(), z1.view()];
    let output = OutputRequest::LocalAndGlobal;
    for &(ksg_type, p, mi_global, mi_groups, cmi_global, cmi_groups) in &MIXED_LOCAL_FIXTURES {
        let metric = MinkowskiP::try_new(p).unwrap();
        let cfg = zero_radius_config(ksg_type, metric);
        let tag = format!("mixed p={p} {ksg_type:?}");
        let mi_locals = mixed_grouped_locals(mi_groups);
        let mi = ksg_mi(&[x.view(), y.view()], &cfg, output, cpu()).unwrap();
        assert_close(mi.global, mi_global, &tag);
        assert_locals_close(mi.local.as_ref().unwrap(), &mi_locals, &tag);
        let const_mi = MixedMi::new(&[x.clone(), y.clone()], 2, 0.0)
            .with_type(ksg_type)
            .with_metric(metric);
        assert_close(const_mi.global_value(), mi_global, &tag);
        assert_locals_close(&const_mi.local_values(), &mi_locals, &tag);
        let cmi_locals = mixed_grouped_locals(cmi_groups);
        let cmi = ksg_cmi(&[x.view(), y.view()], &cond, &cfg, output, cpu()).unwrap();
        assert_close(cmi.global, cmi_global, &tag);
        assert_locals_close(cmi.local.as_ref().unwrap(), &cmi_locals, &tag);
        let cmi_single = ksg_cmi(&[x.view(), y.view()], &[z.view()], &cfg, output, cpu()).unwrap();
        assert_eq!(cmi_single, cmi, "{tag} single vs split condition blocks");
        let const_cmi = MixedCmi::new(&[x.clone(), y.clone()], &z, 2, 0.0)
            .with_type(ksg_type)
            .with_metric(metric);
        assert_close(const_cmi.global_value(), cmi_global, &tag);
        assert_locals_close(&const_cmi.local_values(), &cmi_locals, &tag);
    }
}

#[test]
fn ksg_zero_radius_mixed_global_matrix_matches_python() {
    let (x, y, z) = zero_radius_mixed_blocks();
    let z0 = z.slice(s![.., 0..1]).to_owned();
    let z1 = z.slice(s![.., 1..2]).to_owned();
    let cond = [z0.view(), z1.view()];
    let global = OutputRequest::GlobalOnly;
    for (ksg_type, table) in [
        (KsgType::Type1, &MIXED_TYPE1_GLOBAL[..]),
        (KsgType::Type2, &MIXED_TYPE2_GLOBAL[..]),
    ] {
        for &(p, mi_global, cmi_global) in table {
            let metric = MinkowskiP::try_new(p).unwrap();
            let cfg = zero_radius_config(ksg_type, metric);
            let tag = format!("mixed global p={p} {ksg_type:?}");
            let mi = ksg_mi(&[x.view(), y.view()], &cfg, global, cpu()).unwrap();
            assert_close(mi.global, mi_global, &tag);
            let const_mi = MixedMi::new(&[x.clone(), y.clone()], 2, 0.0)
                .with_type(ksg_type)
                .with_metric(metric);
            assert_close(const_mi.global_value(), mi_global, &tag);
            let cmi = ksg_cmi(&[x.view(), y.view()], &cond, &cfg, global, cpu()).unwrap();
            assert_close(cmi.global, cmi_global, &tag);
            let const_cmi = MixedCmi::new(&[x.clone(), y.clone()], &z, 2, 0.0)
                .with_type(ksg_type)
                .with_metric(metric);
            assert_close(const_cmi.global_value(), cmi_global, &tag);
        }
    }
}

// Noise breaks exact duplicates so these cases exercise non-zero-radius parity.
#[test]
fn ksg_noise_on_duplicate_blocks_matches_pre_noised_const_estimators() {
    let (x, y, z) = zero_radius_mixed_blocks();
    let (level, seed) = (0.05, 2026);
    let noisy_mi = pre_noise_blocks(&[&x, &y], level, seed);
    let noisy_cmi = pre_noise_blocks(&[&x, &y, &z], level, seed);
    let metric = MinkowskiP::TWO;
    let cfg = zero_radius_config(KsgType::Type1, metric)
        .with_noise(level, Some(seed))
        .unwrap();
    let output = OutputRequest::LocalAndGlobal;
    let mi = ksg_mi(&[x.view(), y.view()], &cfg, output, cpu()).unwrap();
    let want_mi = MixedMi::new(&noisy_mi, 2, 0.0)
        .with_type(KsgType::Type1)
        .with_metric(metric);
    assert_eq!(mi.global.to_bits(), want_mi.global_value().to_bits());
    assert_eq!(mi.local, Some(want_mi.local_values()));
    let cmi = ksg_cmi(&[x.view(), y.view()], &[z.view()], &cfg, output, cpu()).unwrap();
    let want_cmi = MixedCmi::new(
        &[noisy_cmi[0].clone(), noisy_cmi[1].clone()],
        &noisy_cmi[2],
        2,
        0.0,
    )
    .with_type(KsgType::Type1)
    .with_metric(metric);
    assert_eq!(cmi.global.to_bits(), want_cmi.global_value().to_bits());
    assert_eq!(cmi.local, Some(want_cmi.local_values()));
}
