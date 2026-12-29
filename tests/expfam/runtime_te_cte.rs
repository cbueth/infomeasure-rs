// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "expfam-runtime")]

//! Tests for the runtime-dimensional expfam TE/CTE API.

use super::runtime_support::{
    NoiseVariants, assert_noise_overflow, assert_policy_and_alt_bits_equal,
    assert_seeded_noise_contract, pre_noise_blocks_with_rng as pre_noise_blocks, views,
};
use infomeasure::estimators::KsgType;
use infomeasure::estimators::approaches::MinkowskiP;
use infomeasure::estimators::approaches::expfam::ksg::{
    KsgConditionalTransferEntropy, KsgTransferEntropy,
};
use infomeasure::estimators::approaches::expfam::renyi::{
    RenyiConditionalTransferEntropy, RenyiTransferEntropy,
};
use infomeasure::estimators::approaches::expfam::tsallis::{
    TsallisConditionalTransferEntropy, TsallisTransferEntropy,
};
use infomeasure::estimators::approaches::expfam::{
    ExpfamError, KsgConfig, KsgCteConfig, KsgTeConfig, MAX_DIMENSION, NoiseConfig, OutputRequest,
    RenyiConfig, RenyiCteConfig, RenyiTeConfig, TsallisConfig, TsallisCteConfig, TsallisTeConfig,
    WorkerPolicy, ksg_cmi, ksg_cte, ksg_mi, ksg_te, renyi_cmi, renyi_cte, renyi_mi, renyi_te,
    tsallis_cmi, tsallis_cte, tsallis_mi, tsallis_te,
};
use infomeasure::estimators::traits::{GlobalValue, LocalValues};
use ndarray::{Array1, Array2, array};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand_distr::Normal;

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

fn te_fixture() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let x = array![
        [0.1],
        [0.45],
        [1.2],
        [0.3],
        [1.7],
        [2.25],
        [1.1],
        [0.75],
        [2.4],
        [1.9],
        [0.55],
        [2.85],
        [1.35],
        [0.25],
        [2.1],
        [1.65]
    ];
    let y = array![
        [0.2],
        [0.8],
        [0.35],
        [1.45],
        [0.9],
        [1.15],
        [2.3],
        [1.75],
        [0.5],
        [2.05],
        [1.6],
        [0.65],
        [2.55],
        [1.0],
        [0.4],
        [1.95]
    ];
    let z = array![
        [1.1],
        [0.4],
        [1.85],
        [0.7],
        [2.2],
        [0.55],
        [1.5],
        [0.95],
        [2.65],
        [1.25],
        [0.3],
        [2.35],
        [0.85],
        [1.75],
        [2.0],
        [0.15]
    ];
    (x, y, z)
}

// ---------------------------------------------------------------------------
// Config validation and aliases
// ---------------------------------------------------------------------------

#[test]
fn te_cte_config_aliases_and_embedding_validation() {
    let ksg = KsgTeConfig::new(2).unwrap();
    assert_eq!(ksg, KsgConfig::new(2).unwrap());
    assert_eq!(ksg, KsgCteConfig::new(2).unwrap());
    assert_eq!(ksg.src_hist_len, 1);
    assert_eq!(ksg.dest_hist_len, 1);
    assert_eq!(ksg.cond_hist_len, 1);
    assert_eq!(ksg.step_size, 1);
    assert_eq!(ksg.metric, MinkowskiP::INF);
    assert_eq!(ksg.ksg_type, KsgType::Type1);

    let configured = KsgTeConfig::new(2)
        .unwrap()
        .with_embedding(2, 3, 4, 5)
        .unwrap()
        .with_type(KsgType::Type2)
        .with_minkowski_p(1.5)
        .unwrap()
        .with_base(2.0)
        .unwrap()
        .with_noise(0.01, Some(7))
        .unwrap();
    assert_eq!(configured.src_hist_len, 2);
    assert_eq!(configured.dest_hist_len, 3);
    assert_eq!(configured.cond_hist_len, 4);
    assert_eq!(configured.step_size, 5);
    assert_eq!(configured.ksg_type, KsgType::Type2);
    assert_eq!(configured.metric, MinkowskiP::new(1.5));
    assert_eq!(configured.noise.level, 0.01);
    assert!(!configured.force_cpu);

    assert_eq!(
        RenyiTeConfig::new(2, 0.5).unwrap(),
        RenyiConfig::new(2, 0.5).unwrap()
    );
    assert_eq!(
        RenyiCteConfig::new(2, 0.5).unwrap(),
        RenyiConfig::new(2, 0.5).unwrap()
    );
    assert_eq!(
        TsallisTeConfig::new(2, 0.5).unwrap(),
        TsallisConfig::new(2, 0.5).unwrap()
    );
    assert_eq!(
        TsallisCteConfig::new(2, 0.5).unwrap(),
        TsallisConfig::new(2, 0.5).unwrap()
    );
    assert_eq!(RenyiConfig::new(2, 0.5).unwrap().noise, NoiseConfig::none());
    assert_eq!(
        TsallisConfig::new(2, 0.5).unwrap().noise,
        NoiseConfig::none()
    );
    assert_eq!(
        RenyiTeConfig::new(2, 0.5)
            .unwrap()
            .with_noise(0.01, Some(7))
            .unwrap()
            .noise,
        NoiseConfig::seeded(0.01, 7).unwrap()
    );
    assert_eq!(
        TsallisCteConfig::new(2, 0.5)
            .unwrap()
            .with_noise_config(NoiseConfig::seeded(0.02, 9).unwrap())
            .unwrap()
            .noise,
        NoiseConfig::seeded(0.02, 9).unwrap()
    );
    let renyi = RenyiTeConfig::new(2, 0.5)
        .unwrap()
        .with_embedding(2, 3, 4, 5)
        .unwrap();
    assert_eq!(renyi.metric, MinkowskiP::TWO);
    assert_eq!(renyi.step_size, 5);
    let tsallis = TsallisCteConfig::new(2, 1.5)
        .unwrap()
        .with_embedding(2, 3, 4, 5)
        .unwrap()
        .with_base(f64::NAN)
        .unwrap();
    assert_eq!(tsallis.step_size, 5);
    assert!(tsallis.base.is_nan(), "q != 1 ignores base validation");
    // Embedding fields are only validated by the TE/CTE entry points that use
    // them, so the shared builder stores zero values for ignored fields.
    let zero_embedding = TsallisConfig::new(2, 1.0)
        .unwrap()
        .with_embedding(0, 0, 0, 0)
        .unwrap();
    assert_eq!(zero_embedding.src_hist_len, 0);
    assert_eq!(zero_embedding.dest_hist_len, 0);
    assert_eq!(zero_embedding.cond_hist_len, 0);
    assert_eq!(zero_embedding.step_size, 0);
    let ksg_zero_cond = KsgConfig::new(2)
        .unwrap()
        .with_embedding(1, 1, 0, 1)
        .unwrap();
    assert_eq!(ksg_zero_cond.cond_hist_len, 0);
    let renyi_zero_step = RenyiConfig::new(2, 0.5)
        .unwrap()
        .with_embedding(1, 1, 1, 0)
        .unwrap();
    assert_eq!(renyi_zero_step.step_size, 0);

    // The builder still validates core config fields.
    let mut bad_core = KsgConfig::new(2).unwrap();
    bad_core.base = 1.0;
    assert!(matches!(
        bad_core.with_embedding(1, 1, 1, 1),
        Err(ExpfamError::InvalidBase { .. })
    ));
    assert!(matches!(
        KsgConfig::new(0),
        Err(ExpfamError::InvalidK { k: 0 })
    ));
    assert!(matches!(
        RenyiConfig::new(2, 0.0),
        Err(ExpfamError::InvalidAlpha { .. })
    ));
    assert!(matches!(
        TsallisConfig::new(2, -1.0),
        Err(ExpfamError::InvalidQ { .. })
    ));
    assert!(matches!(
        KsgConfig::new(2).unwrap().with_base(1.0),
        Err(ExpfamError::InvalidBase { .. })
    ));
    assert!(matches!(
        KsgConfig::new(2).unwrap().with_noise(-1.0, Some(1)),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    for level in [-0.5, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            RenyiConfig::new(2, 0.5).unwrap().with_noise(level, Some(1)),
            Err(ExpfamError::InvalidNoise { .. })
        ));
        assert!(matches!(
            TsallisConfig::new(2, 0.5)
                .unwrap()
                .with_noise(level, Some(1)),
            Err(ExpfamError::InvalidNoise { .. })
        ));
    }
    assert!(matches!(
        KsgConfig::new(2).unwrap().with_minkowski_p(0.5),
        Err(ExpfamError::InvalidMetric { .. })
    ));
}

// ---------------------------------------------------------------------------
// Validation and structured errors
// ---------------------------------------------------------------------------

#[test]
fn te_cte_validation_errors_are_structured() {
    let global = OutputRequest::GlobalOnly;
    let x = lcg_matrix(12, 2, 11);
    let y = lcg_matrix(12, 1, 13);
    let z = lcg_matrix(12, 2, 17);
    let ksg = KsgConfig::new(2).unwrap();
    let renyi = RenyiConfig::new(2, 0.5).unwrap();
    let tsallis = TsallisConfig::new(2, 0.5).unwrap();

    assert!(matches!(
        ksg_te(&[], &[y.view()], &ksg, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        ksg_te(&[x.view()], &[], &ksg, global, cpu()),
        Err(ExpfamError::TooFewVariables {
            minimum: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        ksg_cte(&[x.view()], &[y.view()], &[], &ksg, global, cpu()),
        Err(ExpfamError::TooFewConditionBlocks {
            minimum: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        renyi_cte(&[x.view()], &[y.view()], &[], &renyi, global, cpu()),
        Err(ExpfamError::TooFewConditionBlocks { .. })
    ));
    assert!(matches!(
        tsallis_cte(&[x.view()], &[y.view()], &[], &tsallis, global, cpu()),
        Err(ExpfamError::TooFewConditionBlocks { .. })
    ));

    let empty_rows = Array2::<f64>::zeros((0, 2));
    assert!(matches!(
        ksg_te(
            &[empty_rows.view()],
            &[empty_rows.view()],
            &ksg,
            global,
            cpu()
        ),
        Err(ExpfamError::EmptyData)
    ));
    let zero_condition_rows = Array2::<f64>::zeros((0, 2));
    assert!(matches!(
        ksg_cte(
            &[x.view()],
            &[y.view()],
            &[zero_condition_rows.view()],
            &ksg,
            global,
            cpu()
        ),
        Err(ExpfamError::EmptyData)
    ));
    assert!(matches!(
        renyi_cte(
            &[x.view()],
            &[y.view()],
            &[zero_condition_rows.view()],
            &renyi,
            global,
            cpu()
        ),
        Err(ExpfamError::EmptyData)
    ));
    let empty_cols = Array2::<f64>::zeros((12, 0));
    assert!(matches!(
        ksg_te(&[x.view()], &[empty_cols.view()], &ksg, global, cpu()),
        Err(ExpfamError::EmptyColumns { block: 0 })
    ));
    assert!(matches!(
        renyi_te(&[x.view()], &[empty_cols.view()], &renyi, global, cpu()),
        Err(ExpfamError::EmptyColumns { block: 0 })
    ));

    let shorter = lcg_matrix(10, 1, 19);
    assert!(matches!(
        ksg_te(&[x.view()], &[shorter.view()], &ksg, global, cpu()),
        Err(ExpfamError::RowCountMismatch {
            expected: 12,
            actual: 10
        })
    ));
    assert!(matches!(
        renyi_cte(
            &[x.view()],
            &[y.view()],
            &[shorter.view()],
            &renyi,
            global,
            cpu()
        ),
        Err(ExpfamError::RowCountMismatch {
            expected: 12,
            actual: 10
        })
    ));
    assert!(matches!(
        tsallis_te(&[x.view()], &[shorter.view()], &tsallis, global, cpu()),
        Err(ExpfamError::RowCountMismatch { .. })
    ));

    let mut bad = x.clone();
    bad[[4, 1]] = f64::NAN;
    assert!(matches!(
        ksg_te(&[bad.view()], &[y.view()], &ksg, global, cpu()),
        Err(ExpfamError::NonFiniteInput { row: 4, column: 1 })
    ));
    let mut bad_cond = z.clone();
    bad_cond[[7, 0]] = f64::INFINITY;
    assert!(matches!(
        renyi_cte(
            &[x.view()],
            &[y.view()],
            &[bad_cond.view()],
            &renyi,
            global,
            cpu()
        ),
        Err(ExpfamError::NonFiniteInput { row: 7, column: 0 })
    ));
    assert!(matches!(
        tsallis_cte(
            &[x.view()],
            &[y.view()],
            &[bad_cond.view()],
            &tsallis,
            global,
            cpu()
        ),
        Err(ExpfamError::NonFiniteInput { row: 7, column: 0 })
    ));

    // max_delay >= n is rejected explicitly for TE and CTE.
    let too_long = KsgConfig::new(1)
        .unwrap()
        .with_embedding(2, 1, 1, 6)
        .unwrap();
    assert!(matches!(
        ksg_te(&[x.view()], &[y.view()], &too_long, global, cpu()),
        Err(ExpfamError::MaxDelayExceedsData {
            max_delay: 12,
            n_samples: 12
        })
    ));
    let too_long_cte = RenyiConfig::new(1, 0.5)
        .unwrap()
        .with_embedding(1, 1, 4, 3)
        .unwrap();
    assert!(matches!(
        renyi_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &too_long_cte,
            global,
            cpu()
        ),
        Err(ExpfamError::MaxDelayExceedsData {
            max_delay: 12,
            n_samples: 12
        })
    ));
    let too_long_tsallis = TsallisConfig::new(1, 0.5)
        .unwrap()
        .with_embedding(12, 1, 1, 1)
        .unwrap();
    assert!(matches!(
        tsallis_te(&[x.view()], &[y.view()], &too_long_tsallis, global, cpu()),
        Err(ExpfamError::MaxDelayExceedsData { .. })
    ));

    // k < S is checked against the embedded sample count, not raw rows.
    let short_embed = KsgConfig::new(1)
        .unwrap()
        .with_embedding(2, 1, 1, 3)
        .unwrap(); // max_delay=6, rows=7 -> S=1
    let tiny_x = lcg_matrix(7, 1, 23);
    let tiny_y = lcg_matrix(7, 1, 29);
    assert!(matches!(
        ksg_te(
            &[tiny_x.view()],
            &[tiny_y.view()],
            &short_embed,
            global,
            cpu()
        ),
        Err(ExpfamError::InsufficientSelfSamples { k: 1, n_samples: 1 })
    ));
    let tiny_renyi = RenyiConfig::new(1, 0.5)
        .unwrap()
        .with_embedding(2, 1, 1, 3)
        .unwrap();
    assert!(matches!(
        renyi_te(
            &[tiny_x.view()],
            &[tiny_y.view()],
            &tiny_renyi,
            global,
            cpu()
        ),
        Err(ExpfamError::InsufficientSelfSamples { k: 1, n_samples: 1 })
    ));

    // Zero histories/step stored directly in the config are rejected at entry.
    let mut zero_src = ksg.clone();
    zero_src.src_hist_len = 0;
    assert!(matches!(
        ksg_te(&[x.view()], &[y.view()], &zero_src, global, cpu()),
        Err(ExpfamError::InvalidHistory {
            field: "src_hist_len",
            length: 0
        })
    ));
    let mut zero_step = renyi.clone();
    zero_step.step_size = 0;
    assert!(matches!(
        renyi_te(&[x.view()], &[y.view()], &zero_step, global, cpu()),
        Err(ExpfamError::InvalidStepSize { step_size: 0 })
    ));
    let mut zero_cond = tsallis.clone();
    zero_cond.cond_hist_len = 0;
    assert!(matches!(
        tsallis_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &zero_cond,
            global,
            cpu()
        ),
        Err(ExpfamError::InvalidHistory {
            field: "cond_hist_len",
            length: 0
        })
    ));

    // Overflowing history * step arithmetic is rejected before allocation.
    let overflow = KsgConfig::new(1)
        .unwrap()
        .with_embedding(usize::MAX, 1, 1, 2)
        .unwrap();
    assert!(matches!(
        ksg_te(&[x.view()], &[y.view()], &overflow, global, cpu()),
        Err(ExpfamError::DimensionOverflow)
    ));
    assert!(matches!(
        ksg_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &overflow,
            global,
            cpu()
        ),
        Err(ExpfamError::DimensionOverflow)
    ));

    // Corrupted config fields are validated before computation.
    let mut bad_base = ksg.clone();
    bad_base.base = 1.0;
    assert!(matches!(
        ksg_te(&[x.view()], &[y.view()], &bad_base, global, cpu()),
        Err(ExpfamError::InvalidBase { .. })
    ));
    let mut bad_noise = ksg.clone();
    bad_noise.noise.level = -0.1;
    assert!(matches!(
        ksg_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &bad_noise,
            global,
            cpu()
        ),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    assert!(matches!(
        renyi.clone().with_minkowski_p(0.5),
        Err(ExpfamError::InvalidMetric { .. })
    ));
    let mut bad_alpha = renyi.clone();
    bad_alpha.alpha = 0.0;
    assert!(matches!(
        renyi_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &bad_alpha,
            global,
            cpu()
        ),
        Err(ExpfamError::InvalidAlpha { .. })
    ));
    let mut bad_q = tsallis.clone();
    bad_q.q = f64::NAN;
    assert!(matches!(
        tsallis_te(&[x.view()], &[y.view()], &bad_q, global, cpu()),
        Err(ExpfamError::InvalidQ { .. })
    ));
    let mut bad_tsallis_base = TsallisConfig::new(1, 1.0).unwrap();
    bad_tsallis_base.base = 1.0;
    assert!(matches!(
        tsallis_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &bad_tsallis_base,
            global,
            cpu()
        ),
        Err(ExpfamError::InvalidBase { .. })
    ));

    assert!(matches!(
        ksg_te(
            &[x.view()],
            &[y.view()],
            &ksg,
            global,
            WorkerPolicy::Threads(0)
        ),
        Err(ExpfamError::InvalidWorkers { workers: 0 })
    ));
    assert!(matches!(
        renyi_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &renyi,
            global,
            WorkerPolicy::Threads(0)
        ),
        Err(ExpfamError::InvalidWorkers { workers: 0 })
    ));

    // Rényi/Tsallis TE/CTE are global only.
    let local = OutputRequest::LocalAndGlobal;
    assert!(matches!(
        renyi_te(&[x.view()], &[y.view()], &renyi, local, cpu()),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));
    assert!(matches!(
        renyi_cte(&[x.view()], &[y.view()], &[z.view()], &renyi, local, cpu()),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));
    assert!(matches!(
        tsallis_te(&[x.view()], &[y.view()], &tsallis, local, cpu()),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));
    assert!(matches!(
        tsallis_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &tsallis,
            local,
            cpu()
        ),
        Err(ExpfamError::LocalValuesUnsupported { .. })
    ));
}

#[test]
fn ignored_embedding_fields_do_not_reject_te_mi_or_cmi() {
    let rows = 16usize;
    let x = lcg_matrix(rows, 2, 53);
    let y = lcg_matrix(rows, 1, 59);
    let z = lcg_matrix(rows, 1, 61);
    let global = OutputRequest::GlobalOnly;

    // TE ignores cond_hist_len: zero behaves exactly like default.
    let ksg = KsgConfig::new(2).unwrap();
    let ksg_zero_cond = KsgConfig::new(2)
        .unwrap()
        .with_embedding(1, 1, 0, 1)
        .unwrap();
    assert_eq!(
        ksg_te(&[x.view()], &[y.view()], &ksg, global, cpu())
            .unwrap()
            .global
            .to_bits(),
        ksg_te(&[x.view()], &[y.view()], &ksg_zero_cond, global, cpu())
            .unwrap()
            .global
            .to_bits()
    );
    let renyi = RenyiConfig::new(2, 0.5).unwrap();
    let renyi_zero_cond = RenyiConfig::new(2, 0.5)
        .unwrap()
        .with_embedding(1, 1, 0, 1)
        .unwrap();
    assert_eq!(
        renyi_te(&[x.view()], &[y.view()], &renyi, global, cpu())
            .unwrap()
            .global
            .to_bits(),
        renyi_te(&[x.view()], &[y.view()], &renyi_zero_cond, global, cpu())
            .unwrap()
            .global
            .to_bits()
    );
    let tsallis = TsallisConfig::new(2, 1.5).unwrap();
    let tsallis_zero_cond = TsallisConfig::new(2, 1.5)
        .unwrap()
        .with_embedding(1, 1, 0, 1)
        .unwrap();
    assert_eq!(
        tsallis_te(&[x.view()], &[y.view()], &tsallis, global, cpu())
            .unwrap()
            .global
            .to_bits(),
        tsallis_te(&[x.view()], &[y.view()], &tsallis_zero_cond, global, cpu())
            .unwrap()
            .global
            .to_bits()
    );

    // CTE validates cond_hist_len for every family.
    for result in [
        ksg_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &ksg_zero_cond,
            global,
            cpu(),
        )
        .map(|_| ()),
        renyi_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &renyi_zero_cond,
            global,
            cpu(),
        )
        .map(|_| ()),
        tsallis_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &tsallis_zero_cond,
            global,
            cpu(),
        )
        .map(|_| ()),
    ] {
        assert!(matches!(
            result,
            Err(ExpfamError::InvalidHistory {
                field: "cond_hist_len",
                length: 0
            })
        ));
    }

    // MI/CMI ignore all embedding fields, including zero histories and step.
    let ksg_zero_embedding = KsgConfig::new(2)
        .unwrap()
        .with_embedding(0, 0, 0, 0)
        .unwrap();
    assert_eq!(
        ksg_mi(&[x.view(), y.view()], &ksg, global, cpu())
            .unwrap()
            .global
            .to_bits(),
        ksg_mi(&[x.view(), y.view()], &ksg_zero_embedding, global, cpu())
            .unwrap()
            .global
            .to_bits()
    );
    assert!(
        ksg_cmi(
            &[x.view(), y.view()],
            &[z.view()],
            &ksg_zero_embedding,
            global,
            cpu()
        )
        .is_ok()
    );
    let renyi_zero_embedding = RenyiConfig::new(2, 0.5)
        .unwrap()
        .with_embedding(0, 0, 0, 0)
        .unwrap();
    assert_eq!(
        renyi_mi(&[x.view(), y.view()], &renyi, global, cpu())
            .unwrap()
            .global
            .to_bits(),
        renyi_mi(&[x.view(), y.view()], &renyi_zero_embedding, global, cpu())
            .unwrap()
            .global
            .to_bits()
    );
    assert!(
        renyi_cmi(
            &[x.view(), y.view()],
            &[z.view()],
            &renyi_zero_embedding,
            global,
            cpu()
        )
        .is_ok()
    );
    let tsallis_zero_embedding = TsallisConfig::new(2, 1.5)
        .unwrap()
        .with_embedding(0, 0, 0, 0)
        .unwrap();
    assert_eq!(
        tsallis_mi(&[x.view(), y.view()], &tsallis, global, cpu())
            .unwrap()
            .global
            .to_bits(),
        tsallis_mi(
            &[x.view(), y.view()],
            &tsallis_zero_embedding,
            global,
            cpu()
        )
        .unwrap()
        .global
        .to_bits()
    );
    assert!(
        tsallis_cmi(
            &[x.view(), y.view()],
            &[z.view()],
            &tsallis_zero_embedding,
            global,
            cpu()
        )
        .is_ok()
    );
}

#[test]
fn te_cte_enforce_embedded_dimension_cap_32_and_32_success() {
    let global = OutputRequest::GlobalOnly;
    let rows = 22usize;
    // TE: source 2 cols + destination 15 cols (future + past) = 32.
    let src2 = lcg_matrix(rows, 2, 31);
    let dst15 = lcg_matrix(rows, 15, 37);
    let ksg = KsgConfig::new(2).unwrap().with_minkowski_p(2.0).unwrap();
    let te32 = ksg_te(&[src2.view()], &[dst15.view()], &ksg, global, cpu()).unwrap();
    let want = KsgTransferEntropy::<1, 1, 1, 2, 15, 32, 17, 15, 30>::new(&src2, &dst15, 2, 0.0)
        .with_minkowski_p(2.0)
        .global_value();
    assert_close(te32.global, want, "32D KSG TE");

    let renyi = RenyiConfig::new(2, 0.5).unwrap();
    let renyi32 = renyi_te(&[src2.view()], &[dst15.view()], &renyi, global, cpu()).unwrap();
    assert_close(
        renyi32.global,
        RenyiTransferEntropy::<1, 1, 1, 2, 15, 32, 17, 15, 30>::new(&src2, &dst15, 2, 0.5, 0.0)
            .global_value(),
        "32D Renyi TE",
    );
    let tsallis = TsallisConfig::new(2, 0.5).unwrap();
    let tsallis32 = tsallis_te(&[src2.view()], &[dst15.view()], &tsallis, global, cpu()).unwrap();
    assert_close(
        tsallis32.global,
        TsallisTransferEntropy::<1, 1, 1, 2, 15, 32, 17, 15, 30>::new(&src2, &dst15, 2, 0.5, 0.0)
            .global_value(),
        "32D Tsallis TE",
    );
    assert_eq!(MAX_DIMENSION, 32);
    assert_eq!(2 + 15 * 2, MAX_DIMENSION);

    // TE one source column narrower and one destination column wider totals
    // 33 embedded dimensions (1 + 16*(1+1) = 33).
    let src1 = lcg_matrix(rows, 1, 39);
    let dst16 = lcg_matrix(rows, 16, 41);
    assert_eq!(1 + 16 * 2, MAX_DIMENSION + 1);
    assert!(matches!(
        ksg_te(&[src1.view()], &[dst16.view()], &ksg, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        renyi_te(&[src1.view()], &[dst16.view()], &renyi, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        tsallis_te(&[src1.view()], &[dst16.view()], &tsallis, global, cpu()),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));

    // CTE: source 2 + destination 13 (future + past = 26) + condition 4 = 32.
    let dst13 = lcg_matrix(rows, 13, 43);
    let cond4 = lcg_matrix(rows, 4, 47);
    let cte32 = ksg_cte(
        &[src2.view()],
        &[dst13.view()],
        &[cond4.view()],
        &ksg,
        global,
        cpu(),
    )
    .unwrap();
    let want_cte = KsgConditionalTransferEntropy::<1, 1, 1, 1, 2, 13, 4, 32, 19, 17, 30>::new(
        &src2, &dst13, &cond4, 2, 0.0,
    )
    .with_minkowski_p(2.0)
    .global_value();
    assert_close(cte32.global, want_cte, "32D KSG CTE");
    assert_eq!(2 + 13 * 2 + 4, MAX_DIMENSION);

    // Condition one column wider totals 33 embedded dimensions.
    let cond5 = lcg_matrix(rows, 5, 53);
    assert_eq!(2 + 13 * 2 + 5, MAX_DIMENSION + 1);
    assert!(matches!(
        ksg_cte(
            &[src2.view()],
            &[dst13.view()],
            &[cond5.view()],
            &ksg,
            global,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        renyi_cte(
            &[src2.view()],
            &[dst13.view()],
            &[cond5.view()],
            &renyi,
            global,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
    assert!(matches!(
        tsallis_cte(
            &[src2.view()],
            &[dst13.view()],
            &[cond5.view()],
            &tsallis,
            global,
            cpu()
        ),
        Err(ExpfamError::UnsupportedDimension { dimension: 33 })
    ));
}

// ---------------------------------------------------------------------------
// Python hardcoded fixture parity
// ---------------------------------------------------------------------------

#[test]
fn ksg_te_cte_match_python_fixtures() {
    let (x, y, z) = te_fixture();
    let local = OutputRequest::LocalAndGlobal;
    let global = OutputRequest::GlobalOnly;

    let te = ksg_te(
        &[x.view()],
        &[y.view()],
        &KsgConfig::new(2).unwrap(),
        local,
        cpu(),
    )
    .unwrap();
    assert_close(te.global, 0.4084391534391534, "KSG TE fixture default");
    assert_locals_close(
        te.local.as_ref().unwrap(),
        &[
            0.6166666666666667,
            1.5928571428571425,
            -0.06547619047619069,
            0.08333333333333304,
            -0.6043650793650786,
            1.0928571428571425,
            -0.25,
            0.33333333333333315,
            0.9499999999999998,
            0.4500000000000002,
            0.0,
            0.8845238095238095,
            0.0,
            0.7833333333333333,
            0.2595238095238095,
        ],
        "KSG TE fixture default local",
    );

    let te_slice = ksg_te(
        &[x.view()],
        &[y.view()],
        &KsgConfig::new(2)
            .unwrap()
            .with_embedding(2, 3, 1, 2)
            .unwrap(),
        local,
        cpu(),
    )
    .unwrap();
    assert_close(te_slice.global, 0.0, "KSG TE fixture histories/step");
    assert_eq!(te_slice.local.as_ref().unwrap().len(), 5);

    // Multivariate source grouped from two blocks (Type2, p=1.5, base=2).
    let te_multi = ksg_te(
        &[x.view(), z.view()],
        &[y.view()],
        &KsgConfig::new(2)
            .unwrap()
            .with_type(KsgType::Type2)
            .with_minkowski_p(1.5)
            .unwrap()
            .with_base(2.0)
            .unwrap()
            .with_embedding(2, 2, 1, 3)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        te_multi.global,
        -1.3224704541482166,
        "KSG TE fixture multivar/type2/p1.5/base2",
    );

    let cte = ksg_cte(
        &[x.view()],
        &[y.view()],
        &[z.view()],
        &KsgConfig::new(2).unwrap(),
        local,
        cpu(),
    )
    .unwrap();
    assert_close(cte.global, 0.47222222222222215, "KSG CTE fixture default");
    assert_locals_close(
        cte.local.as_ref().unwrap(),
        &[
            0.0,
            0.5,
            0.3666666666666667,
            0.33333333333333315,
            -0.04999999999999982,
            1.4499999999999997,
            -0.16666666666666696,
            0.5833333333333331,
            0.5,
            0.25,
            0.5,
            0.7833333333333333,
            0.0,
            2.083333333333333,
            -0.04999999999999982,
        ],
        "KSG CTE fixture default local",
    );

    let cte_slice = ksg_cte(
        &[x.view()],
        &[y.view()],
        &[z.view()],
        &KsgConfig::new(2)
            .unwrap()
            .with_type(KsgType::Type2)
            .with_minkowski_p(3.0)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap(),
        local,
        cpu(),
    )
    .unwrap();
    assert_close(
        cte_slice.global,
        -0.9666666666666667,
        "KSG CTE fixture histories/step/type2/p3",
    );
    assert_eq!(cte_slice.local.as_ref().unwrap().len(), 6);

    // Multivariate condition grouped from two blocks.
    let cte_multi = ksg_cte(
        &[x.view(), z.view()],
        &[y.view()],
        &[z.view(), y.view()],
        &KsgConfig::new(2)
            .unwrap()
            .with_embedding(1, 2, 1, 1)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        cte_multi.global,
        0.2559523809523808,
        "KSG CTE fixture multivar cond",
    );
}

#[test]
fn renyi_tsallis_te_cte_match_python_fixtures() {
    let (x, y, z) = te_fixture();
    let global = OutputRequest::GlobalOnly;

    let renyi_te_default = renyi_te(
        &[x.view()],
        &[y.view()],
        &RenyiConfig::new(2, 1.0).unwrap().with_base(2.0).unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        renyi_te_default.global,
        0.7661814635153441,
        "Renyi TE fixture default alpha=1 base=2",
    );
    assert!(renyi_te_default.local.is_none());

    let renyi_te_slice = renyi_te(
        &[x.view()],
        &[y.view()],
        &RenyiConfig::new(2, 0.7)
            .unwrap()
            .with_base(2.0)
            .unwrap()
            .with_embedding(2, 2, 1, 2)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        renyi_te_slice.global,
        0.6745238279213179,
        "Renyi TE fixture h(2,2) step2 alpha=0.7 base=2",
    );

    let renyi_te_multi = renyi_te(
        &[x.view(), z.view()],
        &[y.view()],
        &RenyiConfig::new(2, 1.5)
            .unwrap()
            .with_base(10.0)
            .unwrap()
            .with_embedding(2, 1, 1, 2)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        renyi_te_multi.global,
        -0.10604485161565047,
        "Renyi TE fixture multivar alpha=1.5 base=10",
    );

    let renyi_cte_slice = renyi_cte(
        &[x.view()],
        &[y.view()],
        &[z.view()],
        &RenyiConfig::new(2, 0.7)
            .unwrap()
            .with_base(2.0)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        renyi_cte_slice.global,
        0.3001652583460803,
        "Renyi CTE fixture h(2,1,2) step2 alpha=0.7 base=2",
    );

    let renyi_cte_multi = renyi_cte(
        &[x.view(), z.view()],
        &[y.view()],
        &[z.view(), y.view()],
        &RenyiConfig::new(2, 1.5)
            .unwrap()
            .with_base(10.0)
            .unwrap()
            .with_embedding(1, 2, 1, 1)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        renyi_cte_multi.global,
        0.3657575298750846,
        "Renyi CTE fixture multivar cond",
    );
    assert!(renyi_cte_multi.local.is_none());

    let tsallis_te_default = tsallis_te(
        &[x.view()],
        &[y.view()],
        &TsallisConfig::new(2, 1.0).unwrap().with_base(2.0).unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        tsallis_te_default.global,
        0.7661814635153441,
        "Tsallis TE fixture default q=1 base=2",
    );
    assert_close(
        tsallis_te_default.global,
        renyi_te_default.global,
        "Tsallis q=1 vs Renyi alpha=1 TE fixture",
    );

    let tsallis_te_slice = tsallis_te(
        &[x.view()],
        &[y.view()],
        &TsallisConfig::new(2, 1.5)
            .unwrap()
            .with_base(2.0)
            .unwrap()
            .with_embedding(2, 2, 1, 2)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        tsallis_te_slice.global,
        0.3026771660473413,
        "Tsallis TE fixture h(2,2) step2 q=1.5",
    );

    let tsallis_te_multi = tsallis_te(
        &[x.view(), z.view()],
        &[y.view()],
        &TsallisConfig::new(2, 1.5)
            .unwrap()
            .with_base(10.0)
            .unwrap()
            .with_embedding(2, 1, 1, 2)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        tsallis_te_multi.global,
        0.41260275886210085,
        "Tsallis TE fixture multivar q=1.5 ignores base",
    );

    let tsallis_cte_slice = tsallis_cte(
        &[x.view()],
        &[y.view()],
        &[z.view()],
        &TsallisConfig::new(2, 1.5)
            .unwrap()
            .with_base(2.0)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        tsallis_cte_slice.global,
        0.15176764376084906,
        "Tsallis CTE fixture h(2,1,2) step2 q=1.5",
    );

    let tsallis_cte_multi = tsallis_cte(
        &[x.view(), z.view()],
        &[y.view()],
        &[z.view(), y.view()],
        &TsallisConfig::new(2, 1.5)
            .unwrap()
            .with_base(10.0)
            .unwrap()
            .with_embedding(1, 2, 1, 1)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap();
    assert_close(
        tsallis_cte_multi.global,
        0.19771410466966888,
        "Tsallis CTE fixture multivar cond",
    );
    assert!(tsallis_cte_multi.local.is_none());
}

// ---------------------------------------------------------------------------
// Const-generic parity across types, metrics and histories
// ---------------------------------------------------------------------------

#[test]
fn ksg_te_cte_match_const_estimators_across_types_metrics_and_histories() {
    let rows = 32usize;
    let k = 3usize;
    let src = lcg_matrix(rows, 2, 101);
    let dst = lcg_matrix(rows, 1, 103);
    let cond = lcg_matrix(rows, 2, 107);

    for p in METRICS {
        let metric = MinkowskiP::try_new(p).unwrap();
        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            let cfg = KsgConfig::new(k)
                .unwrap()
                .with_type(ksg_type)
                .with_metric(metric)
                .unwrap()
                .with_embedding(2, 3, 2, 2)
                .unwrap();
            let te = ksg_te(
                &[src.view()],
                &[dst.view()],
                &cfg,
                OutputRequest::LocalAndGlobal,
                cpu(),
            )
            .unwrap();
            let want_te = KsgTransferEntropy::<2, 3, 2, 2, 1, 8, 7, 3, 4>::new(&src, &dst, k, 0.0)
                .with_type(ksg_type)
                .with_metric(metric);
            assert_close(
                te.global,
                want_te.global_value(),
                &format!("KSG TE p={p} {ksg_type:?} global"),
            );
            assert_locals_close(
                te.local.as_ref().unwrap(),
                &want_te.local_values().to_vec(),
                &format!("KSG TE p={p} {ksg_type:?} local"),
            );

            let cte_cfg = cfg.clone().with_embedding(2, 1, 2, 2).unwrap();
            let cte = ksg_cte(
                &[src.view()],
                &[dst.view()],
                &[cond.view()],
                &cte_cfg,
                OutputRequest::LocalAndGlobal,
                cpu(),
            )
            .unwrap();
            let want_cte = KsgConditionalTransferEntropy::<2, 1, 2, 2, 2, 1, 2, 10, 9, 5, 6>::new(
                &src, &dst, &cond, k, 0.0,
            )
            .with_type(ksg_type)
            .with_metric(metric);
            assert_close(
                cte.global,
                want_cte.global_value(),
                &format!("KSG CTE p={p} {ksg_type:?} global"),
            );
            assert_locals_close(
                cte.local.as_ref().unwrap(),
                &want_cte.local_values().to_vec(),
                &format!("KSG CTE p={p} {ksg_type:?} local"),
            );
        }
    }
}

#[test]
fn renyi_tsallis_te_cte_match_const_estimators_across_metrics_and_histories() {
    let rows = 24usize;
    let k = 3usize;
    let src = lcg_matrix(rows, 2, 127);
    let dst = lcg_matrix(rows, 1, 131);
    let cond = lcg_matrix(rows, 2, 137);

    for p in METRICS {
        let metric = MinkowskiP::try_new(p).unwrap();
        for (alpha, base) in [(0.5, 2.0), (1.0, std::f64::consts::E), (1.5, 10.0)] {
            let cfg = RenyiConfig::new(k, alpha)
                .unwrap()
                .with_metric(metric)
                .unwrap()
                .with_base(base)
                .unwrap()
                .with_embedding(2, 2, 2, 2)
                .unwrap();
            let te = renyi_te(
                &[src.view()],
                &[dst.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let want_te =
                RenyiTransferEntropy::<2, 2, 2, 2, 1, 7, 6, 2, 3>::new(&src, &dst, k, alpha, 0.0)
                    .with_metric(metric)
                    .with_base(base)
                    .global_value();
            assert_close(
                te.global,
                want_te,
                &format!("Renyi TE p={p} alpha={alpha} base={base}"),
            );

            let cte_cfg = cfg.clone().with_embedding(2, 1, 2, 2).unwrap();
            let cte = renyi_cte(
                &[src.view()],
                &[dst.view()],
                &[cond.view()],
                &cte_cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let want_cte =
                RenyiConditionalTransferEntropy::<2, 1, 2, 2, 2, 1, 2, 10, 9, 5, 6>::new(
                    &src, &dst, &cond, k, alpha, 0.0,
                )
                .with_metric(metric)
                .with_base(base)
                .global_value();
            assert_close(
                cte.global,
                want_cte,
                &format!("Renyi CTE p={p} alpha={alpha} base={base}"),
            );
        }

        for (q, base) in [(0.5, 2.0), (1.0, std::f64::consts::E), (1.5, 10.0)] {
            let cfg = TsallisConfig::new(k, q)
                .unwrap()
                .with_metric(metric)
                .unwrap()
                .with_base(base)
                .unwrap()
                .with_embedding(2, 2, 2, 2)
                .unwrap();
            let te = tsallis_te(
                &[src.view()],
                &[dst.view()],
                &cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let want_te =
                TsallisTransferEntropy::<2, 2, 2, 2, 1, 7, 6, 2, 3>::new(&src, &dst, k, q, 0.0)
                    .with_metric(metric)
                    .with_base(base)
                    .global_value();
            assert_close(
                te.global,
                want_te,
                &format!("Tsallis TE p={p} q={q} base={base}"),
            );

            let cte_cfg = cfg.clone().with_embedding(2, 1, 2, 2).unwrap();
            let cte = tsallis_cte(
                &[src.view()],
                &[dst.view()],
                &[cond.view()],
                &cte_cfg,
                OutputRequest::GlobalOnly,
                cpu(),
            )
            .unwrap();
            let want_cte =
                TsallisConditionalTransferEntropy::<2, 1, 2, 2, 2, 1, 2, 10, 9, 5, 6>::new(
                    &src, &dst, &cond, k, q, 0.0,
                )
                .with_metric(metric)
                .with_base(base)
                .global_value();
            assert_close(
                cte.global,
                want_cte,
                &format!("Tsallis CTE p={p} q={q} base={base}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Local length/order and branch/base rules
// ---------------------------------------------------------------------------

#[test]
fn ksg_local_length_is_embedded_sample_count_in_base_order() {
    let rows = 29usize;
    let src = lcg_matrix(rows, 2, 139);
    let dst = lcg_matrix(rows, 1, 149);
    let cond = lcg_matrix(rows, 1, 151);
    for (src_hist, dest_hist, cond_hist, step) in
        [(1, 1, 1, 1), (2, 3, 1, 2), (2, 1, 3, 3), (3, 2, 2, 4)]
    {
        let te_max_delay = src_hist.max(dest_hist) * step;
        let te_rows = (rows - te_max_delay).div_ceil(step);
        let cte_max_delay = src_hist.max(dest_hist).max(cond_hist) * step;
        let cte_rows = (rows - cte_max_delay).div_ceil(step);
        let cfg = KsgConfig::new(2)
            .unwrap()
            .with_embedding(src_hist, dest_hist, cond_hist, step)
            .unwrap();
        let te = ksg_te(
            &[src.view()],
            &[dst.view()],
            &cfg,
            OutputRequest::LocalAndGlobal,
            cpu(),
        )
        .unwrap();
        let te_local = te.local.as_ref().unwrap();
        assert_eq!(te_local.len(), te_rows);
        assert_close(te_local.mean().unwrap(), te.global, "KSG TE local mean");

        let cte = ksg_cte(
            &[src.view()],
            &[dst.view()],
            &[cond.view()],
            &cfg,
            OutputRequest::LocalAndGlobal,
            cpu(),
        )
        .unwrap();
        let cte_local = cte.local.as_ref().unwrap();
        assert_eq!(cte_local.len(), cte_rows);
        assert_close(cte_local.mean().unwrap(), cte.global, "KSG CTE local mean");

        let global_te = ksg_te(
            &[src.view()],
            &[dst.view()],
            &cfg,
            OutputRequest::GlobalOnly,
            cpu(),
        )
        .unwrap();
        assert_eq!(te.global.to_bits(), global_te.global.to_bits());
        assert!(global_te.local.is_none());
        let global_cte = ksg_cte(
            &[src.view()],
            &[dst.view()],
            &[cond.view()],
            &cfg,
            OutputRequest::GlobalOnly,
            cpu(),
        )
        .unwrap();
        assert_eq!(cte.global.to_bits(), global_cte.global.to_bits());
        assert!(global_cte.local.is_none());
    }
}

#[test]
fn renyi_tsallis_branch_and_base_rules() {
    let (x, y, z) = te_fixture();
    let global = OutputRequest::GlobalOnly;

    for base in [2.0, 10.0] {
        let renyi_cfg = RenyiConfig::new(2, 1.0)
            .unwrap()
            .with_base(base)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap();
        let tsallis_cfg = TsallisConfig::new(2, 1.0)
            .unwrap()
            .with_base(base)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap();
        assert_close(
            tsallis_te(&[x.view()], &[y.view()], &tsallis_cfg, global, cpu())
                .unwrap()
                .global,
            renyi_te(&[x.view()], &[y.view()], &renyi_cfg, global, cpu())
                .unwrap()
                .global,
            &format!("Tsallis q=1 vs Renyi alpha=1 TE base={base}"),
        );
        assert_close(
            tsallis_cte(
                &[x.view()],
                &[y.view()],
                &[z.view()],
                &tsallis_cfg,
                global,
                cpu(),
            )
            .unwrap()
            .global,
            renyi_cte(
                &[x.view()],
                &[y.view()],
                &[z.view()],
                &renyi_cfg,
                global,
                cpu(),
            )
            .unwrap()
            .global,
            &format!("Tsallis q=1 vs Renyi alpha=1 CTE base={base}"),
        );

        let natural_renyi = renyi_te(
            &[x.view()],
            &[y.view()],
            &RenyiConfig::new(2, 1.0)
                .unwrap()
                .with_embedding(2, 1, 2, 2)
                .unwrap(),
            global,
            cpu(),
        )
        .unwrap()
        .global;
        assert_close(
            renyi_te(&[x.view()], &[y.view()], &renyi_cfg, global, cpu())
                .unwrap()
                .global,
            natural_renyi / base.ln(),
            &format!("Renyi Shannon TE base={base}"),
        );
    }

    // Tsallis q != 1 ignores base entirely, including unsupported values.
    let natural_te = tsallis_te(
        &[x.view()],
        &[y.view()],
        &TsallisConfig::new(2, 1.5)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let natural_cte = tsallis_cte(
        &[x.view()],
        &[y.view()],
        &[z.view()],
        &TsallisConfig::new(2, 1.5)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap(),
        global,
        cpu(),
    )
    .unwrap()
    .global;
    for base in [0.0, -2.0, 1.0, 10.0, f64::NAN] {
        let cfg = TsallisConfig::new(2, 1.5)
            .unwrap()
            .with_base(base)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap();
        let te = tsallis_te(&[x.view()], &[y.view()], &cfg, global, cpu()).unwrap();
        assert_eq!(
            te.global.to_bits(),
            natural_te.to_bits(),
            "Tsallis TE q!=1 ignores base={base}"
        );
        let cte = tsallis_cte(&[x.view()], &[y.view()], &[z.view()], &cfg, global, cpu()).unwrap();
        assert_eq!(
            cte.global.to_bits(),
            natural_cte.to_bits(),
            "Tsallis CTE q!=1 ignores base={base}"
        );
    }
}

// ---------------------------------------------------------------------------
// Noise policy and ordering
// ---------------------------------------------------------------------------

#[test]
fn ksg_te_cte_noise_is_once_before_embedding_and_deterministic() {
    let x = lcg_matrix(40, 1, 157);
    let w = lcg_matrix(40, 1, 163);
    let y = lcg_matrix(40, 1, 167);
    let z = lcg_matrix(40, 1, 173);
    let local = OutputRequest::LocalAndGlobal;
    let cfg = KsgConfig::new(2)
        .unwrap()
        .with_embedding(2, 1, 2, 2)
        .unwrap();

    // Zero noise ignores the seed and matches an unseeded zero-noise call.
    let zero_seeded = cfg.clone().with_noise(0.0, Some(9876)).unwrap();
    let zero_plain = cfg.clone().with_noise(0.0, None).unwrap();
    let zero_te = ksg_te(&[x.view()], &[y.view()], &zero_seeded, local, cpu()).unwrap();
    assert_eq!(
        zero_te,
        ksg_te(&[x.view()], &[y.view()], &zero_plain, local, cpu()).unwrap()
    );
    let zero_cte = ksg_cte(
        &[x.view()],
        &[y.view()],
        &[z.view()],
        &zero_seeded,
        local,
        cpu(),
    )
    .unwrap();
    assert_eq!(
        zero_cte,
        ksg_cte(
            &[x.view()],
            &[y.view()],
            &[z.view()],
            &zero_plain,
            local,
            cpu()
        )
        .unwrap()
    );

    let level = 0.03;
    let seed = 2026;
    let seeded = cfg.clone().with_noise(level, Some(seed)).unwrap();
    let first = ksg_te(&[x.view(), w.view()], &[y.view()], &seeded, local, cpu()).unwrap();
    let second = ksg_te(&[x.view(), w.view()], &[y.view()], &seeded, local, cpu()).unwrap();
    assert_eq!(first, second, "KSG TE seeded noise must reproduce bitwise");
    assert_ne!(
        first.global.to_bits(),
        ksg_te(
            &[x.view(), w.view()],
            &[y.view()],
            &zero_plain,
            local,
            cpu()
        )
        .unwrap()
        .global
        .to_bits()
    );
    let other_seed = cfg.clone().with_noise(level, Some(seed + 1)).unwrap();
    assert_ne!(
        first.global.to_bits(),
        ksg_te(
            &[x.view(), w.view()],
            &[y.view()],
            &other_seed,
            local,
            cpu()
        )
        .unwrap()
        .global
        .to_bits()
    );

    // Explicit pre-noise in source-block, destination-block order matches.
    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, level).unwrap();
    let noisy_src = pre_noise_blocks(&[&x, &w], &mut rng, &normal);
    let noisy_dst = pre_noise_blocks(&[&y], &mut rng, &normal);
    let pre = ksg_te(
        &[noisy_src[0].view(), noisy_src[1].view()],
        &[noisy_dst[0].view()],
        &zero_plain,
        local,
        cpu(),
    )
    .unwrap();
    assert_eq!(first.global.to_bits(), pre.global.to_bits());
    assert_eq!(first.local, pre.local);

    // Swapping source block order changes the deterministic noise assignment
    // and matches the corresponding pre-noise order.
    let swapped = ksg_te(&[w.view(), x.view()], &[y.view()], &seeded, local, cpu()).unwrap();
    assert_ne!(first.global.to_bits(), swapped.global.to_bits());
    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, level).unwrap();
    let noisy_src_swapped = pre_noise_blocks(&[&w, &x], &mut rng, &normal);
    let noisy_dst_swapped = pre_noise_blocks(&[&y], &mut rng, &normal);
    let pre_swapped = ksg_te(
        &[noisy_src_swapped[0].view(), noisy_src_swapped[1].view()],
        &[noisy_dst_swapped[0].view()],
        &zero_plain,
        local,
        cpu(),
    )
    .unwrap();
    assert_eq!(swapped.global.to_bits(), pre_swapped.global.to_bits());
    assert_eq!(swapped.local, pre_swapped.local);

    // CTE applies noise to source, destination, then condition blocks.
    let cte_seeded = ksg_cte(&[x.view()], &[y.view()], &[z.view()], &seeded, local, cpu()).unwrap();
    assert_eq!(
        cte_seeded,
        ksg_cte(&[x.view()], &[y.view()], &[z.view()], &seeded, local, cpu()).unwrap()
    );
    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, level).unwrap();
    let noisy_src = pre_noise_blocks(&[&x], &mut rng, &normal);
    let noisy_dst = pre_noise_blocks(&[&y], &mut rng, &normal);
    let noisy_cond = pre_noise_blocks(&[&z], &mut rng, &normal);
    let pre_cte = ksg_cte(
        &[noisy_src[0].view()],
        &[noisy_dst[0].view()],
        &[noisy_cond[0].view()],
        &zero_plain,
        local,
        cpu(),
    )
    .unwrap();
    assert_eq!(cte_seeded.global.to_bits(), pre_cte.global.to_bits());
    assert_eq!(cte_seeded.local, pre_cte.local);
    assert_ne!(cte_seeded.global.to_bits(), zero_cte.global.to_bits());

    // Overflowing finite noise is rejected, never propagated.
    let huge = array![[f64::MAX], [f64::MAX], [f64::MAX], [f64::MAX]];
    let mut saw_overflow = false;
    for seed in 0..128u64 {
        let cfg = KsgConfig::new(1)
            .unwrap()
            .with_noise(f64::MAX, Some(seed))
            .unwrap();
        match ksg_te(
            &[huge.view()],
            &[huge.view()],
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
// Workers, parallel bit parity and force_cpu
// ---------------------------------------------------------------------------

#[test]
fn worker_policies_and_force_cpu_are_equivalent_for_te_cte() {
    let x = lcg_matrix(32, 2, 211);
    let y = lcg_matrix(32, 1, 223);
    let z = lcg_matrix(32, 1, 227);
    let ksg = KsgConfig::new(3)
        .unwrap()
        .with_minkowski_p(1.5)
        .unwrap()
        .with_embedding(2, 1, 1, 1)
        .unwrap();
    let renyi = RenyiConfig::new(3, 0.5)
        .unwrap()
        .with_embedding(2, 1, 1, 1)
        .unwrap();
    let tsallis = TsallisConfig::new(3, 1.5)
        .unwrap()
        .with_embedding(2, 1, 1, 1)
        .unwrap();

    let policies = [
        WorkerPolicy::Default,
        WorkerPolicy::Serial,
        WorkerPolicy::Threads(1),
        WorkerPolicy::Threads(2),
    ];
    let baseline_ksg_te = ksg_te(
        &[x.view()],
        &[y.view()],
        &ksg,
        OutputRequest::LocalAndGlobal,
        policies[0],
    )
    .unwrap();
    let baseline_ksg_cte = ksg_cte(
        &[x.view()],
        &[y.view()],
        &[z.view()],
        &ksg,
        OutputRequest::LocalAndGlobal,
        policies[0],
    )
    .unwrap();
    let baseline_renyi_te = renyi_te(
        &[x.view()],
        &[y.view()],
        &renyi,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();
    let baseline_renyi_cte = renyi_cte(
        &[x.view()],
        &[y.view()],
        &[z.view()],
        &renyi,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();
    let baseline_tsallis_te = tsallis_te(
        &[x.view()],
        &[y.view()],
        &tsallis,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();
    let baseline_tsallis_cte = tsallis_cte(
        &[x.view()],
        &[y.view()],
        &[z.view()],
        &tsallis,
        OutputRequest::GlobalOnly,
        policies[0],
    )
    .unwrap();

    for policy in policies {
        assert_eq!(
            ksg_te(
                &[x.view()],
                &[y.view()],
                &ksg,
                OutputRequest::LocalAndGlobal,
                policy
            )
            .unwrap(),
            baseline_ksg_te,
            "KSG TE {policy:?}"
        );
        assert_eq!(
            ksg_cte(
                &[x.view()],
                &[y.view()],
                &[z.view()],
                &ksg,
                OutputRequest::LocalAndGlobal,
                policy
            )
            .unwrap(),
            baseline_ksg_cte,
            "KSG CTE {policy:?}"
        );
        assert_eq!(
            renyi_te(
                &[x.view()],
                &[y.view()],
                &renyi,
                OutputRequest::GlobalOnly,
                policy
            )
            .unwrap(),
            baseline_renyi_te,
            "Renyi TE {policy:?}"
        );
        assert_eq!(
            renyi_cte(
                &[x.view()],
                &[y.view()],
                &[z.view()],
                &renyi,
                OutputRequest::GlobalOnly,
                policy
            )
            .unwrap(),
            baseline_renyi_cte,
            "Renyi CTE {policy:?}"
        );
        assert_eq!(
            tsallis_te(
                &[x.view()],
                &[y.view()],
                &tsallis,
                OutputRequest::GlobalOnly,
                policy
            )
            .unwrap(),
            baseline_tsallis_te,
            "Tsallis TE {policy:?}"
        );
        assert_eq!(
            tsallis_cte(
                &[x.view()],
                &[y.view()],
                &[z.view()],
                &tsallis,
                OutputRequest::GlobalOnly,
                policy
            )
            .unwrap(),
            baseline_tsallis_cte,
            "Tsallis CTE {policy:?}"
        );
    }

    // force_cpu is propagated to every family/sub-estimator and does not
    // change valid results.
    let cpu_x = lcg_matrix(28, 2, 229);
    let cpu_y = lcg_matrix(28, 1, 233);
    let cpu_z = lcg_matrix(28, 1, 239);
    for p in METRICS {
        let ksg_cpu = KsgConfig::new(3)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_embedding(2, 1, 1, 1)
            .unwrap()
            .with_force_cpu(true);
        let ksg_gpu = ksg_cpu.clone().with_force_cpu(false);
        assert_eq!(
            ksg_te(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &ksg_cpu,
                OutputRequest::LocalAndGlobal,
                cpu()
            )
            .unwrap(),
            ksg_te(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &ksg_gpu,
                OutputRequest::LocalAndGlobal,
                cpu()
            )
            .unwrap()
        );
        assert_eq!(
            ksg_cte(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &[cpu_z.view()],
                &ksg_cpu,
                OutputRequest::LocalAndGlobal,
                cpu()
            )
            .unwrap(),
            ksg_cte(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &[cpu_z.view()],
                &ksg_gpu,
                OutputRequest::LocalAndGlobal,
                cpu()
            )
            .unwrap()
        );

        let renyi_cpu = RenyiConfig::new(3, 0.5)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_embedding(2, 1, 1, 1)
            .unwrap()
            .with_force_cpu(true);
        let renyi_gpu = renyi_cpu.clone().with_force_cpu(false);
        assert_eq!(
            renyi_te(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &renyi_cpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits(),
            renyi_te(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &renyi_gpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits()
        );
        assert_eq!(
            renyi_cte(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &[cpu_z.view()],
                &renyi_cpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits(),
            renyi_cte(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &[cpu_z.view()],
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
            .with_embedding(2, 1, 1, 1)
            .unwrap()
            .with_force_cpu(true);
        let tsallis_gpu = tsallis_cpu.clone().with_force_cpu(false);
        assert_eq!(
            tsallis_te(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &tsallis_cpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits(),
            tsallis_te(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &tsallis_gpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits()
        );
        assert_eq!(
            tsallis_cte(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &[cpu_z.view()],
                &tsallis_cpu,
                OutputRequest::GlobalOnly,
                cpu()
            )
            .unwrap()
            .global
            .to_bits(),
            tsallis_cte(
                &[cpu_x.view()],
                &[cpu_y.view()],
                &[cpu_z.view()],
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

#[cfg(feature = "parallel")]
#[test]
fn ksg_te_cte_general_metric_parallel_matches_serial_bits() {
    use rayon::ThreadPoolBuilder;

    let n = 600usize;
    let x = lcg_matrix(n, 2, 251);
    let y = lcg_matrix(n, 1, 257);
    let z1 = lcg_matrix(n, 1, 263);
    let z2 = lcg_matrix(n, 1, 269);
    // p=1.5 exercises the general metric joint-radius and marginal-scan paths.
    // histories/step cover embedding and two condition blocks.
    let cfg = KsgConfig::new(3)
        .unwrap()
        .with_minkowski_p(1.5)
        .unwrap()
        .with_embedding(2, 1, 2, 1)
        .unwrap();

    let run = |policy: WorkerPolicy| {
        (
            ksg_te(
                &[x.view()],
                &[y.view()],
                &cfg,
                OutputRequest::LocalAndGlobal,
                policy,
            )
            .unwrap(),
            ksg_cte(
                &[x.view()],
                &[y.view()],
                &[z1.view(), z2.view()],
                &cfg,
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
fn renyi_tsallis_te_cte_noise_zero_seeded_and_pre_noise_before_embedding() {
    let rows = 40usize;
    let src_a = lcg_matrix(rows, 2, 701);
    let src_b = lcg_matrix(rows, 1, 709);
    let dst = lcg_matrix(rows, 1, 719);
    let cond_a = lcg_matrix(rows, 2, 727);
    let cond_b = lcg_matrix(rows, 1, 733);
    let level = 0.03;
    let seed = 3031;
    let global = OutputRequest::GlobalOnly;
    let src_views = [src_a.view(), src_b.view()];
    let dst_views = [dst.view()];
    let cond_views = [cond_a.view(), cond_b.view()];

    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, level).unwrap();
    let noisy_src = pre_noise_blocks(&[&src_a, &src_b], &mut rng, &normal);
    let noisy_dst = pre_noise_blocks(&[&dst], &mut rng, &normal);
    let noisy_cond = pre_noise_blocks(&[&cond_a, &cond_b], &mut rng, &normal);
    let noisy_src_views = views(&noisy_src);
    let noisy_dst_views = views(&noisy_dst);
    let noisy_cond_views = views(&noisy_cond);

    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, level).unwrap();
    let swapped_src_blocks = pre_noise_blocks(&[&src_b, &src_a], &mut rng, &normal);
    let swapped_dst_blocks = pre_noise_blocks(&[&dst], &mut rng, &normal);
    let swapped_src_views = views(&swapped_src_blocks);
    let swapped_dst_views = views(&swapped_dst_blocks);

    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, level).unwrap();
    let swapped_cond_src_blocks = pre_noise_blocks(&[&src_a, &src_b], &mut rng, &normal);
    let swapped_cond_dst_blocks = pre_noise_blocks(&[&dst], &mut rng, &normal);
    let swapped_cond_blocks = pre_noise_blocks(&[&cond_b, &cond_a], &mut rng, &normal);
    let swapped_cond_src_views = views(&swapped_cond_src_blocks);
    let swapped_cond_dst_views = views(&swapped_cond_dst_blocks);
    let swapped_cond_views = views(&swapped_cond_blocks);

    let renyi_default = RenyiConfig::new(2, 0.75)
        .unwrap()
        .with_embedding(2, 2, 2, 2)
        .unwrap();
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

    let renyi_pre_te = assert_seeded_noise_contract(
        "Renyi TE",
        &renyi_variants,
        |cfg| {
            renyi_te(&src_views, &dst_views, cfg, global, cpu())
                .unwrap()
                .global
        },
        || {
            renyi_te(
                &noisy_src_views,
                &noisy_dst_views,
                &renyi_default,
                global,
                cpu(),
            )
            .unwrap()
            .global
        },
    );
    let renyi_pre_cte = assert_seeded_noise_contract(
        "Renyi CTE",
        &renyi_variants,
        |cfg| {
            renyi_cte(&src_views, &dst_views, &cond_views, cfg, global, cpu())
                .unwrap()
                .global
        },
        || {
            renyi_cte(
                &noisy_src_views,
                &noisy_dst_views,
                &noisy_cond_views,
                &renyi_default,
                global,
                cpu(),
            )
            .unwrap()
            .global
        },
    );
    let renyi_pre_te_swapped = renyi_te(
        &swapped_src_views,
        &swapped_dst_views,
        &renyi_default,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let renyi_seeded_te_swapped = renyi_te(
        &[src_b.view(), src_a.view()],
        &dst_views,
        &renyi_seeded,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_eq!(
        renyi_seeded_te_swapped.to_bits(),
        renyi_pre_te_swapped.to_bits()
    );
    assert_ne!(renyi_pre_te_swapped.to_bits(), renyi_pre_te.to_bits());
    let renyi_pre_cte_swapped = renyi_cte(
        &swapped_cond_src_views,
        &swapped_cond_dst_views,
        &swapped_cond_views,
        &renyi_default,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let renyi_seeded_cte_swapped = renyi_cte(
        &src_views,
        &dst_views,
        &[cond_b.view(), cond_a.view()],
        &renyi_seeded,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_eq!(
        renyi_seeded_cte_swapped.to_bits(),
        renyi_pre_cte_swapped.to_bits()
    );
    assert_ne!(renyi_pre_cte_swapped.to_bits(), renyi_pre_cte.to_bits());

    let tsallis_default = TsallisConfig::new(2, 1.5)
        .unwrap()
        .with_embedding(2, 2, 2, 2)
        .unwrap();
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

    let tsallis_pre_te = assert_seeded_noise_contract(
        "Tsallis TE",
        &tsallis_variants,
        |cfg| {
            tsallis_te(&src_views, &dst_views, cfg, global, cpu())
                .unwrap()
                .global
        },
        || {
            tsallis_te(
                &noisy_src_views,
                &noisy_dst_views,
                &tsallis_default,
                global,
                cpu(),
            )
            .unwrap()
            .global
        },
    );
    let tsallis_pre_cte = assert_seeded_noise_contract(
        "Tsallis CTE",
        &tsallis_variants,
        |cfg| {
            tsallis_cte(&src_views, &dst_views, &cond_views, cfg, global, cpu())
                .unwrap()
                .global
        },
        || {
            tsallis_cte(
                &noisy_src_views,
                &noisy_dst_views,
                &noisy_cond_views,
                &tsallis_default,
                global,
                cpu(),
            )
            .unwrap()
            .global
        },
    );
    let tsallis_pre_te_swapped = tsallis_te(
        &swapped_src_views,
        &swapped_dst_views,
        &tsallis_default,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let tsallis_seeded_te_swapped = tsallis_te(
        &[src_b.view(), src_a.view()],
        &dst_views,
        &tsallis_seeded,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_eq!(
        tsallis_seeded_te_swapped.to_bits(),
        tsallis_pre_te_swapped.to_bits()
    );
    assert_ne!(tsallis_pre_te_swapped.to_bits(), tsallis_pre_te.to_bits());
    let tsallis_pre_cte_swapped = tsallis_cte(
        &swapped_cond_src_views,
        &swapped_cond_dst_views,
        &swapped_cond_views,
        &tsallis_default,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    let tsallis_seeded_cte_swapped = tsallis_cte(
        &src_views,
        &dst_views,
        &[cond_b.view(), cond_a.view()],
        &tsallis_seeded,
        global,
        cpu(),
    )
    .unwrap()
    .global;
    assert_eq!(
        tsallis_seeded_cte_swapped.to_bits(),
        tsallis_pre_cte_swapped.to_bits()
    );
    assert_ne!(tsallis_pre_cte_swapped.to_bits(), tsallis_pre_cte.to_bits());
}

#[test]
fn renyi_tsallis_te_cte_noise_overflow_metrics_workers_and_force_cpu() {
    let global = OutputRequest::GlobalOnly;
    let huge = Array2::from_elem((6, 1), f64::MAX);
    assert_noise_overflow(
        "Renyi TE",
        |seed| {
            RenyiConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| {
            renyi_te(&[huge.view()], &[huge.view()], cfg, global, cpu()).map(|result| result.global)
        },
    );
    assert_noise_overflow(
        "Renyi CTE",
        |seed| {
            RenyiConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| {
            renyi_cte(
                &[huge.view()],
                &[huge.view()],
                &[huge.view()],
                cfg,
                global,
                cpu(),
            )
            .map(|result| result.global)
        },
    );
    assert_noise_overflow(
        "Tsallis TE",
        |seed| {
            TsallisConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| {
            tsallis_te(&[huge.view()], &[huge.view()], cfg, global, cpu())
                .map(|result| result.global)
        },
    );
    assert_noise_overflow(
        "Tsallis CTE",
        |seed| {
            TsallisConfig::new(1, 0.5)
                .unwrap()
                .with_noise(f64::MAX, Some(seed))
                .unwrap()
        },
        |cfg| {
            tsallis_cte(
                &[huge.view()],
                &[huge.view()],
                &[huge.view()],
                cfg,
                global,
                cpu(),
            )
            .map(|result| result.global)
        },
    );

    let rows = 28usize;
    let src = lcg_matrix(rows, 2, 739);
    let dst = lcg_matrix(rows, 1, 743);
    let cond1 = lcg_matrix(rows, 1, 751);
    let cond2 = lcg_matrix(rows, 1, 757);
    let src_views = [src.view()];
    let dst_views = [dst.view()];
    let cond_views = [cond1.view(), cond2.view()];
    let level = 0.02;
    let seed = 99;
    for p in METRICS {
        let renyi_primary = RenyiConfig::new(3, 0.75)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap()
            .with_noise(level, Some(seed))
            .unwrap()
            .with_force_cpu(true);
        let renyi_alt = renyi_primary.clone().with_force_cpu(false);
        assert_policy_and_alt_bits_equal(&renyi_primary, &renyi_alt, |cfg, policy| {
            renyi_te(&src_views, &dst_views, cfg, global, policy)
                .unwrap()
                .global
        });
        assert_policy_and_alt_bits_equal(&renyi_primary, &renyi_alt, |cfg, policy| {
            renyi_cte(&src_views, &dst_views, &cond_views, cfg, global, policy)
                .unwrap()
                .global
        });

        let tsallis_primary = TsallisConfig::new(3, 0.75)
            .unwrap()
            .with_minkowski_p(p)
            .unwrap()
            .with_embedding(2, 1, 2, 2)
            .unwrap()
            .with_noise(level, Some(seed))
            .unwrap()
            .with_force_cpu(true);
        let tsallis_alt = tsallis_primary.clone().with_force_cpu(false);
        assert_policy_and_alt_bits_equal(&tsallis_primary, &tsallis_alt, |cfg, policy| {
            tsallis_te(&src_views, &dst_views, cfg, global, policy)
                .unwrap()
                .global
        });
        assert_policy_and_alt_bits_equal(&tsallis_primary, &tsallis_alt, |cfg, policy| {
            tsallis_cte(&src_views, &dst_views, &cond_views, cfg, global, policy)
                .unwrap()
                .global
        });
    }

    let mut bad_renyi = RenyiConfig::new(2, 0.5).unwrap();
    bad_renyi.noise.level = -0.1;
    assert!(matches!(
        renyi_te(&src_views, &dst_views, &bad_renyi, global, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    assert!(matches!(
        renyi_cte(
            &src_views,
            &dst_views,
            &[cond1.view()],
            &bad_renyi,
            global,
            cpu()
        ),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    let mut bad_tsallis = TsallisConfig::new(2, 0.5).unwrap();
    bad_tsallis.noise.level = f64::INFINITY;
    assert!(matches!(
        tsallis_te(&src_views, &dst_views, &bad_tsallis, global, cpu()),
        Err(ExpfamError::InvalidNoise { .. })
    ));
    assert!(matches!(
        tsallis_cte(
            &src_views,
            &dst_views,
            &[cond1.view()],
            &bad_tsallis,
            global,
            cpu()
        ),
        Err(ExpfamError::InvalidNoise { .. })
    ));
}
