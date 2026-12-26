// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "kernel-runtime")]

//! Tests for the runtime-dimensional dedicated kernel API (WP1).
//!
//! Parity targets the const-K [`KernelEntropy`] engine (and the existing const
//! wrapper macros where applicable) using explicit natural-log formulas; the
//! test crate mirrors Python's space column order and dynamic embedding so the
//! runtime formulas/embedding are checked independently of the runtime module
//! itself.

use approx::assert_relative_eq;
use infomeasure::estimators::approaches::kernel::runtime::{
    EmbeddingSpec, KernelConfig, KernelKind, MeasureResult, OutputRequest, WorkerPolicy,
    conditional_mutual_information, conditional_transfer_entropy, cross_entropy, entropy,
    mutual_information, transfer_entropy,
};
use infomeasure::estimators::approaches::kernel::{KernelEntropy, KernelError};
use infomeasure::estimators::{GlobalValue, LocalValues};
use infomeasure::{new_kernel_cmi, new_kernel_cte, new_kernel_mi, new_kernel_te};
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate, s};

#[cfg(feature = "gpu")]
use crate::test_helpers::assert_hardware_gpu_adapter;

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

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

/// Deterministic pseudo-random row-major matrix (LCG, no RNG dependency).
fn lcg_matrix(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
    let mut state = seed | 1;
    Array2::from_shape_fn((rows, cols), |_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    })
}

fn cpu_config(kind: &str, bandwidth: f64) -> KernelConfig {
    KernelConfig::new(KernelKind::parse(kind).unwrap(), bandwidth)
        .unwrap()
        .with_force_cpu(true)
}

fn assert_scalar_close(got: f64, want: f64, context: &str) {
    if want.is_nan() || got.is_nan() {
        assert!(
            want.is_nan() && got.is_nan(),
            "{context}: got {got}, want {want}"
        );
    } else if want.is_infinite() || got.is_infinite() {
        assert_eq!(got, want, "{context}: got {got}, want {want}");
    } else {
        let tolerance = 1e-10 * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "{context}: got {got}, want {want} (diff {})",
            (got - want).abs()
        );
    }
}

fn assert_locals_close(got: &Array1<f64>, want: &[f64], context: &str) {
    assert_eq!(got.len(), want.len(), "{context}: local length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_scalar_close(*g, *w, &format!("{context} local[{i}]"));
    }
}

fn assert_result_matches(
    result: &MeasureResult,
    want_global: f64,
    want_locals: &[f64],
    context: &str,
) {
    assert_scalar_close(result.global, want_global, &format!("{context} global"));
    let locals = result.local.as_ref().expect("locals requested");
    assert_locals_close(locals, want_locals, context);
}

fn concat_columns(frames: &[Array2<f64>]) -> Array2<f64> {
    let views: Vec<ArrayView2<'_, f64>> = frames.iter().map(|f| f.view()).collect();
    concatenate(Axis(1), &views).expect("non-empty column concatenation")
}

/// Self-density from the existing const-K engine (CPU forced).
fn const_density<const K: usize>(data: &Array2<f64>, config: &KernelConfig) -> Vec<f64> {
    assert_eq!(data.ncols(), K);
    let mut est = KernelEntropy::<K>::try_new_with_kernel_type(
        data.clone(),
        config.kernel.as_str().to_string(),
        config.bandwidth,
    )
    .expect("const-K estimator builds");
    est.set_force_cpu(true);
    est.kde_probability_density().to_vec()
}

/// Query-only cross-entropy from the const-K Q model.
fn const_cross<const K: usize>(p: &Array2<f64>, q: &Array2<f64>, config: &KernelConfig) -> f64 {
    assert_eq!(p.ncols(), K);
    assert_eq!(q.ncols(), K);
    let mut q_est = KernelEntropy::<K>::try_new_with_kernel_type(
        q.clone(),
        config.kernel.as_str().to_string(),
        config.bandwidth,
    )
    .expect("const-K Q estimator builds");
    q_est.set_force_cpu(true);
    q_est.try_cross_entropy_at_points(p).expect("cross entropy")
}

fn density_self(data: &Array2<f64>, config: &KernelConfig) -> Vec<f64> {
    dispatch_const!(data.ncols(), const_density, data, config)
}

fn cross_const(p: &Array2<f64>, q: &Array2<f64>, config: &KernelConfig) -> f64 {
    assert_eq!(p.ncols(), q.ncols());
    dispatch_const!(q.ncols(), const_cross, p, q, config)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn manual_entropy(data: &Array2<f64>, config: &KernelConfig) -> (f64, Vec<f64>) {
    let densities = density_self(data, config);
    let locals: Vec<f64> = densities
        .into_iter()
        .map(|d| if d > 0.0 { -d.ln() } else { 0.0 })
        .collect();
    (mean(&locals), locals)
}

fn manual_mi(variables: &[Array2<f64>], config: &KernelConfig) -> (f64, Vec<f64>) {
    let n = variables[0].nrows();
    let joint = concat_columns(variables);
    let p_joint = density_self(&joint, config);
    let mut product = vec![1.0; n];
    for variable in variables {
        let density = density_self(variable, config);
        for row in 0..n {
            product[row] *= density[row];
        }
    }
    let locals: Vec<f64> = (0..n)
        .map(|row| (p_joint[row] / product[row]).ln())
        .collect();
    (mean(&locals), locals)
}

fn manual_cmi(
    data: &[Array2<f64>],
    cond: &[Array2<f64>],
    config: &KernelConfig,
) -> (f64, Vec<f64>) {
    let n = data[0].nrows();
    let cond_frames = cond.to_vec();
    let cond_all = concat_columns(&cond_frames);
    let mut joint_frames = data.to_vec();
    joint_frames.push(cond_all.clone());
    let joint_all = concat_columns(&joint_frames);
    let p_all = density_self(&joint_all, config);
    let p_cond = density_self(&cond_all, config);
    let mut product = vec![1.0; n];
    for data_var in data {
        let frames = vec![data_var.clone(), cond_all.clone()];
        let space = concat_columns(&frames);
        let density = density_self(&space, config);
        for row in 0..n {
            product[row] *= density[row];
        }
    }
    let locals: Vec<f64> = (0..n)
        .map(|row| ((p_all[row] * p_cond[row]) / product[row]).ln())
        .collect();
    (mean(&locals), locals)
}

fn embed_history(
    data: &Array2<f64>,
    hist_len: usize,
    step: usize,
    max_delay: usize,
    rows: usize,
) -> Array2<f64> {
    let cols = data.ncols() * hist_len;
    let mut out = Array2::<f64>::zeros((rows, cols));
    for row in 0..rows {
        let base = max_delay + row * step;
        for lag in 0..hist_len {
            // oldest first: lag 0 is furthest in the past
            let source_row = base - (hist_len - lag) * step;
            for col in 0..data.ncols() {
                out[[row, lag * data.ncols() + col]] = data[[source_row, col]];
            }
        }
    }
    out
}

fn embed_future(data: &Array2<f64>, step: usize, max_delay: usize, rows: usize) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((rows, data.ncols()));
    for row in 0..rows {
        let base = max_delay + row * step;
        for col in 0..data.ncols() {
            out[[row, col]] = data[[base, col]];
        }
    }
    out
}

fn sanitized_ratio_locals(num: &[f64], den: &[f64]) -> Vec<f64> {
    num.iter()
        .zip(den.iter())
        .map(|(&numerator, &denominator)| {
            let value = (numerator / denominator).ln();
            if value.is_finite() { value } else { 0.0 }
        })
        .collect()
}

fn manual_te(
    source: &Array2<f64>,
    dest: &Array2<f64>,
    spec: EmbeddingSpec,
    config: &KernelConfig,
) -> (f64, Vec<f64>) {
    let n = source.nrows();
    let max_delay = spec.src_hist.max(spec.dest_hist) * spec.step;
    let rows = (n - max_delay).div_ceil(spec.step);
    let xp = embed_history(source, spec.src_hist, spec.step, max_delay, rows);
    let yp = embed_history(dest, spec.dest_hist, spec.step, max_delay, rows);
    let yf = embed_future(dest, spec.step, max_delay, rows);
    let joint = concat_columns(&[xp.clone(), yp.clone(), yf.clone()]);
    let xp_yp = concat_columns(&[xp, yp.clone()]);
    let yp_yf = concat_columns(&[yp.clone(), yf]);
    let p_joint = density_self(&joint, config);
    let p_yp = density_self(&yp, config);
    let p_xp_yp = density_self(&xp_yp, config);
    let p_yp_yf = density_self(&yp_yf, config);
    let num: Vec<f64> = (0..rows).map(|i| p_joint[i] * p_yp[i]).collect();
    let den: Vec<f64> = (0..rows).map(|i| p_xp_yp[i] * p_yp_yf[i]).collect();
    let locals = sanitized_ratio_locals(&num, &den);
    (mean(&locals), locals)
}

fn manual_cte(
    source: &Array2<f64>,
    dest: &Array2<f64>,
    cond: &Array2<f64>,
    spec: EmbeddingSpec,
    config: &KernelConfig,
) -> (f64, Vec<f64>) {
    let n = source.nrows();
    let max_delay = spec.src_hist.max(spec.dest_hist).max(spec.cond_hist) * spec.step;
    let rows = (n - max_delay).div_ceil(spec.step);
    let xp = embed_history(source, spec.src_hist, spec.step, max_delay, rows);
    let yp = embed_history(dest, spec.dest_hist, spec.step, max_delay, rows);
    let yf = embed_future(dest, spec.step, max_delay, rows);
    let zp = embed_history(cond, spec.cond_hist, spec.step, max_delay, rows);
    let joint = concat_columns(&[xp.clone(), yp.clone(), yf.clone(), zp.clone()]);
    let yp_zp = concat_columns(&[yp.clone(), zp.clone()]);
    let xp_yp_zp = concat_columns(&[xp, yp.clone(), zp.clone()]);
    let yp_yf_zp = concat_columns(&[yp, yf, zp]);
    let p_joint = density_self(&joint, config);
    let p_yp_zp = density_self(&yp_zp, config);
    let p_xp_yp_zp = density_self(&xp_yp_zp, config);
    let p_yp_yf_zp = density_self(&yp_yf_zp, config);
    let num: Vec<f64> = (0..rows).map(|i| p_joint[i] * p_yp_zp[i]).collect();
    let den: Vec<f64> = (0..rows).map(|i| p_xp_yp_zp[i] * p_yp_yf_zp[i]).collect();
    let locals = sanitized_ratio_locals(&num, &den);
    (mean(&locals), locals)
}

fn local_and_global() -> OutputRequest {
    OutputRequest::LocalAndGlobal
}

// ---------------------------------------------------------------------------
// Config / validation / error semantics
// ---------------------------------------------------------------------------

#[test]
fn runtime_config_kind_worker_and_embedding_validation() {
    for name in ["box", "BOX", "Box"] {
        assert_eq!(KernelKind::parse(name).unwrap(), KernelKind::Box);
    }
    for name in ["gaussian", "GAUSSIAN", "Gaussian"] {
        assert_eq!(KernelKind::parse(name).unwrap(), KernelKind::Gaussian);
    }
    for name in ["", "invalid", "epanechnikov"] {
        assert!(matches!(
            KernelKind::parse(name),
            Err(KernelError::UnsupportedKernel { .. })
        ));
    }
    assert_eq!("box".parse::<KernelKind>().unwrap().as_str(), "box");
    assert_eq!(
        "gaussian".parse::<KernelKind>().unwrap().as_str(),
        "gaussian"
    );

    for bandwidth in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            KernelConfig::new(KernelKind::Box, bandwidth),
            Err(KernelError::InvalidBandwidth { .. })
        ));
    }
    let base = KernelConfig::gaussian(1.0).unwrap();
    assert_eq!(
        base.eigen_threshold,
        infomeasure::estimators::approaches::kernel::DEFAULT_GAUSSIAN_EIGEN_THRESHOLD
    );
    assert!(!base.force_cpu);
    assert!(base.clone().with_force_cpu(true).force_cpu);
    for threshold in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        assert!(matches!(
            base.clone().with_eigen_threshold(threshold),
            Err(KernelError::InvalidEigenThreshold { .. })
        ));
    }
    assert!(base.with_eigen_threshold(0.0).is_ok());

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
        Err(KernelError::InvalidWorkers { workers: 0 })
    ));
    assert!(matches!(
        WorkerPolicy::Threads(0).validate(),
        Err(KernelError::InvalidWorkers { workers: 0 })
    ));

    assert!(matches!(
        EmbeddingSpec::te(0, 1, 1),
        Err(KernelError::InvalidHistory { .. })
    ));
    assert!(matches!(
        EmbeddingSpec::te(1, 1, 0),
        Err(KernelError::InvalidHistory { .. })
    ));
    assert!(matches!(
        EmbeddingSpec::cte(1, 1, 0, 1),
        Err(KernelError::InvalidHistory { .. })
    ));
    assert!(matches!(
        EmbeddingSpec::cte(1, 0, 1, 1),
        Err(KernelError::InvalidHistory { .. })
    ));
    assert_eq!(EmbeddingSpec::te(2, 3, 4).unwrap().cond_hist, 0);
}

#[test]
fn runtime_input_validation_returns_structured_errors_without_panics() {
    let data = lcg_matrix(24, 2, 7);
    let config = cpu_config("box", 1.0);
    let output = local_and_global();

    // Missing variables / empty variables.
    assert!(matches!(
        entropy(&[], &config, output, WorkerPolicy::Default),
        Err(KernelError::TooFewVariables {
            minimum: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        mutual_information(&[data.view()], &config, output, WorkerPolicy::Default),
        Err(KernelError::TooFewVariables {
            minimum: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        conditional_mutual_information(
            &[data.view(), data.view()],
            &[],
            &config,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::TooFewVariables {
            minimum: 1,
            actual: 0
        })
    ));

    // Empty rows / zero columns / mismatched rows.
    let empty_rows = Array2::<f64>::zeros((0, 2));
    let empty_cols = Array2::<f64>::zeros((24, 0));
    assert!(matches!(
        entropy(&[empty_rows.view()], &config, output, WorkerPolicy::Default),
        Err(KernelError::EmptyData)
    ));
    assert!(matches!(
        entropy(&[empty_cols.view()], &config, output, WorkerPolicy::Default),
        Err(KernelError::EmptyColumns { block: 0 })
    ));
    let shorter = lcg_matrix(20, 1, 13);
    assert!(matches!(
        entropy(
            &[data.view(), shorter.view()],
            &config,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::RowCountMismatch {
            expected: 24,
            actual: 20
        })
    ));
    assert!(matches!(
        conditional_mutual_information(
            &[data.view(), data.view()],
            &[shorter.view()],
            &config,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::RowCountMismatch {
            expected: 24,
            actual: 20
        })
    ));

    // Non-finite data and query/query-side non-finite.
    let mut bad = data.clone();
    bad[[3, 1]] = f64::NAN;
    assert!(matches!(
        entropy(&[bad.view()], &config, output, WorkerPolicy::Default),
        Err(KernelError::NonFiniteInput { row: 3, column: 1 })
    ));
    let mut bad_query = data.clone();
    bad_query[[2, 0]] = f64::INFINITY;
    assert!(matches!(
        cross_entropy(
            &[bad_query.view()],
            &[data.view()],
            &config,
            WorkerPolicy::Default
        ),
        Err(KernelError::NonFiniteInput { row: 2, column: 0 })
    ));
    assert!(matches!(
        entropy(&[data.view()], &config, output, WorkerPolicy::Threads(0)),
        Err(KernelError::InvalidWorkers { workers: 0 })
    ));

    // Dimension > 32 through the runtime dispatcher and through combined CMI.
    let too_wide = lcg_matrix(24, 33, 17);
    assert!(matches!(
        entropy(&[too_wide.view()], &config, output, WorkerPolicy::Default),
        Err(KernelError::UnsupportedDimension { dimension: 33 })
    ));
    let wide_a = lcg_matrix(24, 16, 19);
    let wide_b = lcg_matrix(24, 16, 23);
    let wide_cond = lcg_matrix(24, 1, 29);
    assert!(matches!(
        conditional_mutual_information(
            &[wide_a.view(), wide_b.view()],
            &[wide_cond.view()],
            &config,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::UnsupportedDimension { dimension: 33 })
    ));

    // Cross-entropy column mismatch and differing row counts allowed.
    assert!(matches!(
        cross_entropy(
            &[shorter.view()],
            &[data.view()],
            &config,
            WorkerPolicy::Default
        ),
        Err(KernelError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));
    let p_small = lcg_matrix(24, 2, 31);
    let q_large = lcg_matrix(30, 2, 37);
    let cross_ok = cross_entropy(
        &[p_small.view()],
        &[q_large.view()],
        &config,
        WorkerPolicy::Default,
    )
    .unwrap();
    assert!(cross_ok.global.is_finite() && cross_ok.local.is_none());

    // Gaussian degenerates: N=1, rank zero, univariate eigenvalue threshold.
    let gaussian = cpu_config("gaussian", 1.0);
    let one = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();
    assert!(matches!(
        entropy(&[one.view()], &gaussian, output, WorkerPolicy::Default),
        Err(KernelError::TooFewSamples {
            n_samples: 1,
            minimum: 2
        })
    ));
    let constant = Array2::<f64>::from_elem((5, 2), 3.0);
    assert!(matches!(
        entropy(&[constant.view()], &gaussian, output, WorkerPolicy::Default),
        Err(KernelError::EffectiveRankZero)
    ));
    // Tiny but non-zero univariate variance 5e-11 <= default 1e-10.
    let tiny_var = Array2::from_shape_vec((2, 1), vec![0.0, 1.0e-5]).unwrap();
    assert!(matches!(
        entropy(&[tiny_var.view()], &gaussian, output, WorkerPolicy::Default),
        Err(KernelError::EffectiveRankZero)
    ));
    // The same univariate policy is present in the const constructor.
    assert!(matches!(
        KernelEntropy::<1>::try_new_with_kernel_type(
            Array1::from(vec![0.0, 1.0e-5]),
            "gaussian".to_string(),
            1.0
        ),
        Err(KernelError::EffectiveRankZero)
    ));
    // Lowering the threshold makes the same data full-rank.
    let lower_threshold = gaussian.clone().with_eigen_threshold(1.0e-12).unwrap();
    assert!(
        entropy(
            &[tiny_var.view()],
            &lower_threshold,
            output,
            WorkerPolicy::Default
        )
        .is_ok()
    );

    // Box N=1 works: density = 1 / bandwidth -> local = ln(bandwidth).
    let box_n1 = cpu_config("box", 2.0);
    let n1 = entropy(&[one.view()], &box_n1, output, WorkerPolicy::Default).unwrap();
    assert_scalar_close(n1.global, 2.0_f64.ln(), "box N=1 global");
    assert_locals_close(n1.local.as_ref().unwrap(), &[2.0_f64.ln()], "box N=1");
    // Gaussian N=1 is a structured error even for cross Q model.
    assert!(matches!(
        cross_entropy(
            &[one.view()],
            &[one.view()],
            &gaussian,
            WorkerPolicy::Default
        ),
        Err(KernelError::TooFewSamples { .. })
    ));

    // Embedding validation errors and overflow without panics.
    let te_source = lcg_matrix(8, 1, 41);
    let te_dest = lcg_matrix(8, 1, 43);
    let te_cond = lcg_matrix(8, 1, 47);
    let box_cfg = cpu_config("box", 1.0);
    assert!(matches!(
        transfer_entropy(
            te_source.view(),
            te_dest.view(),
            EmbeddingSpec {
                src_hist: 0,
                dest_hist: 1,
                cond_hist: 0,
                step: 1,
            },
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::InvalidHistory { .. })
    ));
    let too_long = EmbeddingSpec {
        src_hist: 4,
        dest_hist: 1,
        cond_hist: 0,
        step: 2,
    };
    assert!(matches!(
        transfer_entropy(
            te_source.view(),
            te_dest.view(),
            too_long,
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::HistoryTooLong {
            n_samples: 8,
            max_delay: 8
        })
    ));
    assert!(matches!(
        conditional_transfer_entropy(
            te_source.view(),
            te_dest.view(),
            shorter.view(),
            EmbeddingSpec::cte(1, 1, 1, 1).unwrap(),
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::RowCountMismatch { .. })
    ));
    let mut bad_series = te_source.clone();
    bad_series[[4, 0]] = f64::NAN;
    assert!(matches!(
        transfer_entropy(
            bad_series.view(),
            te_dest.view(),
            EmbeddingSpec::te(1, 1, 1).unwrap(),
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::NonFiniteInput { row: 4, column: 0 })
    ));
    let overflow_spec = EmbeddingSpec {
        src_hist: usize::MAX,
        dest_hist: 1,
        cond_hist: 0,
        step: 2,
    };
    assert!(matches!(
        transfer_entropy(
            te_source.view(),
            te_dest.view(),
            overflow_spec,
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::HistoryOverflow)
    ));
    let wide_source = lcg_matrix(8, 20, 53);
    let wide_dest = lcg_matrix(8, 20, 59);
    assert!(matches!(
        transfer_entropy(
            wide_source.view(),
            wide_dest.view(),
            EmbeddingSpec::te(1, 1, 1).unwrap(),
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::UnsupportedDimension { .. })
    ));
    // CTE with 3D condition / multivariate history errors remain structured.
    assert!(matches!(
        conditional_transfer_entropy(
            te_source.view(),
            te_dest.view(),
            te_cond.view(),
            EmbeddingSpec {
                src_hist: 0,
                dest_hist: 1,
                cond_hist: 1,
                step: 1,
            },
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::InvalidHistory { .. })
    ));
    // CTE history too long and empty conditional/zero-column errors.
    let cte_too_long = EmbeddingSpec {
        src_hist: 1,
        dest_hist: 1,
        cond_hist: 4,
        step: 2,
    };
    assert!(matches!(
        conditional_transfer_entropy(
            te_source.view(),
            te_dest.view(),
            te_cond.view(),
            cte_too_long,
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::HistoryTooLong {
            n_samples: 8,
            max_delay: 8
        })
    ));
    let empty_series = Array2::<f64>::zeros((0, 1));
    assert!(matches!(
        transfer_entropy(
            empty_series.view(),
            empty_series.view(),
            EmbeddingSpec::te(1, 1, 1).unwrap(),
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::EmptyData)
    ));
    let zero_cols_series = Array2::<f64>::zeros((8, 0));
    assert!(matches!(
        transfer_entropy(
            zero_cols_series.view(),
            te_dest.view(),
            EmbeddingSpec::te(1, 1, 1).unwrap(),
            &box_cfg,
            output,
            WorkerPolicy::Default
        ),
        Err(KernelError::EmptyColumns { block: 0 })
    ));
}

// ---------------------------------------------------------------------------
// Formula goldens and zero-density cross
// ---------------------------------------------------------------------------

#[test]
fn runtime_entropy_and_cross_formula_goldens() {
    // Exact inclusive box boundary parity: [0.1, 0.4] differ by
    // 0.30000000000000004 > 0.3 at bandwidth 0.6, so neither sees the other.
    let data = Array2::from_shape_vec((2, 1), vec![0.1, 0.4]).unwrap();
    let box_cfg = cpu_config("box", 0.6);
    let result = entropy(
        &[data.view()],
        &box_cfg,
        local_and_global(),
        WorkerPolicy::Default,
    )
    .unwrap();
    for local in result.local.as_ref().unwrap() {
        assert_relative_eq!(*local, 0.1823215567939546, epsilon = 1e-12);
    }
    assert_relative_eq!(result.global, 0.1823215567939546, epsilon = 1e-12);

    // Golden from the existing core parity suite: box cross with zero-density
    // P points skipped in the log sum but kept in the 1/N_P denominator.
    let q = Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap();
    let p = Array2::from_shape_vec((3, 1), vec![0.0, 2.0, 0.25]).unwrap();
    let q_cfg = cpu_config("box", 1.0);
    let cross = cross_entropy(&[p.view()], &[q.view()], &q_cfg, WorkerPolicy::Default).unwrap();
    assert_scalar_close(cross.global, 0.46209812037329684, "box cross zero P");
    assert!(cross.local.is_none());
    // Query-only: P can be a single row and can have different rank/rows.
    let p_single = Array2::from_shape_vec((1, 1), vec![0.0]).unwrap();
    let single = cross_entropy(
        &[p_single.view()],
        &[q.view()],
        &q_cfg,
        WorkerPolicy::Default,
    )
    .unwrap();
    assert_scalar_close(single.global, 2.0_f64.ln(), "box cross single query");
    assert!(single.local.is_none());

    // Gaussian far-tail full-sum cross-entropy golden from core parity.
    let gaussian_cfg = cpu_config("gaussian", 0.5);
    let gp = Array2::from_shape_vec((2, 1), vec![0.0, 6.0]).unwrap();
    let gq = Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap();
    let gc = cross_entropy(
        &[gp.view()],
        &[gq.view()],
        &gaussian_cfg,
        WorkerPolicy::Default,
    )
    .unwrap();
    assert_scalar_close(gc.global, 50.563289978965784, "gaussian far-tail cross");
    assert!(gc.local.is_none());

    // GlobalOnly returns no local allocation; LocalAndGlobal values agree.
    let data = lcg_matrix(32, 2, 61);
    let config = cpu_config("box", 1.0);
    let global_only = entropy(
        &[data.view()],
        &config,
        OutputRequest::GlobalOnly,
        WorkerPolicy::Default,
    )
    .unwrap();
    let both = entropy(
        &[data.view()],
        &config,
        local_and_global(),
        WorkerPolicy::Default,
    )
    .unwrap();
    assert!(global_only.local.is_none());
    assert_scalar_close(global_only.global, both.global, "entropy global-only");

    // Joint entropy over multiple variable blocks concatenates columns in order.
    let v1 = lcg_matrix(24, 2, 71);
    let v2 = lcg_matrix(24, 3, 73);
    let joint_data = concat_columns(&[v1.clone(), v2.clone()]);
    for kernel in ["box", "gaussian"] {
        let config = cpu_config(kernel, 1.0);
        let joint = entropy(
            &[v1.view(), v2.view()],
            &config,
            local_and_global(),
            WorkerPolicy::Default,
        )
        .unwrap();
        let (want_global, want_locals) = manual_entropy(&joint_data, &config);
        assert_result_matches(
            &joint,
            want_global,
            &want_locals,
            &format!("joint entropy variable order {kernel}"),
        );
    }

    // Query-only cross-entropy: P may be rank-deficient/constant while Q is
    // full-rank Gaussian; no P covariance/model is built.
    let p_const = Array2::from_shape_vec((3, 2), vec![0.0; 6]).unwrap();
    let q_full =
        Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let cross_rank = cross_entropy(
        &[p_const.view()],
        &[q_full.view()],
        &cpu_config("gaussian", 0.5),
        WorkerPolicy::Default,
    )
    .unwrap();
    assert_scalar_close(
        cross_rank.global,
        0.7343134074657748,
        "query-only cross rank-deficient P",
    );
    assert!(cross_rank.local.is_none());
}

// ---------------------------------------------------------------------------
// Exhaustive K dispatch 1..=32
// ---------------------------------------------------------------------------

#[test]
fn runtime_entropy_and_cross_all_dimensions_both_kernels() {
    for kernel in ["box", "gaussian"] {
        let config = cpu_config(kernel, 0.9);
        for k in 1..=32 {
            let data = lcg_matrix(12, k, 100 + k as u64);
            let result = entropy(
                &[data.view()],
                &config,
                local_and_global(),
                WorkerPolicy::Serial,
            )
            .unwrap();
            let (want_global, want_locals) = manual_entropy(&data, &config);
            assert_result_matches(
                &result,
                want_global,
                &want_locals,
                &format!("entropy {kernel} K={k}"),
            );
            // GlobalOnly agrees and omits locals.
            let global_only = entropy(
                &[data.view()],
                &config,
                OutputRequest::GlobalOnly,
                WorkerPolicy::Serial,
            )
            .unwrap();
            assert!(global_only.local.is_none());
            assert_scalar_close(
                global_only.global,
                want_global,
                &format!("entropy global-only {kernel} K={k}"),
            );

            // Cross: differing row counts P/Q, query-only Q model.
            let p = lcg_matrix(9, k, 200 + k as u64);
            let q = lcg_matrix(12, k, 300 + k as u64);
            let cross =
                cross_entropy(&[p.view()], &[q.view()], &config, WorkerPolicy::Serial).unwrap();
            let want_cross = cross_const(&p, &q, &config);
            assert_scalar_close(cross.global, want_cross, &format!("cross {kernel} K={k}"));
            assert!(cross.local.is_none());
        }
    }
}

#[test]
fn runtime_mi_and_cmi_all_dimensions_both_kernels() {
    for kernel in ["box", "gaussian"] {
        let config = cpu_config(kernel, 0.9);
        for joint_k in 2..=32 {
            // MI with multivariate variables (1 + (K-1)).
            let v1 = lcg_matrix(10, 1, 400 + joint_k as u64);
            let v2 = lcg_matrix(10, joint_k - 1, 500 + joint_k as u64);
            let result = mutual_information(
                &[v1.view(), v2.view()],
                &config,
                local_and_global(),
                WorkerPolicy::Serial,
            )
            .unwrap();
            let (want_global, want_locals) = manual_mi(&[v1, v2], &config);
            assert_result_matches(
                &result,
                want_global,
                &want_locals,
                &format!("MI {kernel} K={joint_k}"),
            );
        }
        for joint_k in 3..=32 {
            // CMI with two multivariate data blocks + 1D condition:
            // 1 + (K-2) + 1 = K.
            let x = lcg_matrix(10, 1, 600 + joint_k as u64);
            let y = lcg_matrix(10, joint_k - 2, 700 + joint_k as u64);
            let z = lcg_matrix(10, 1, 800 + joint_k as u64);
            let result = conditional_mutual_information(
                &[x.view(), y.view()],
                &[z.view()],
                &config,
                local_and_global(),
                WorkerPolicy::Serial,
            )
            .unwrap();
            let (want_global, want_locals) = manual_cmi(&[x, y], &[z], &config);
            assert_result_matches(
                &result,
                want_global,
                &want_locals,
                &format!("CMI {kernel} K={joint_k}"),
            );
        }
    }
}

#[test]
fn runtime_te_and_cte_all_dimensions_both_kernels() {
    for kernel in ["box", "gaussian"] {
        let config = cpu_config(kernel, 0.9);
        // TE joint dimension K = src + 2*dest via multivariate views,
        // histories=1, step=1; achievable K >= 3.
        for joint_k in 3..=32 {
            let dest_cols = if joint_k == 3 { 1 } else { (joint_k - 2) / 2 };
            let src_cols = joint_k - 2 * dest_cols;
            let source = lcg_matrix(12, src_cols, 900 + joint_k as u64);
            let dest = lcg_matrix(12, dest_cols, 1000 + joint_k as u64);
            let spec = EmbeddingSpec::te(1, 1, 1).unwrap();
            let result = transfer_entropy(
                source.view(),
                dest.view(),
                spec,
                &config,
                local_and_global(),
                WorkerPolicy::Serial,
            )
            .unwrap();
            let (want_global, want_locals) = manual_te(&source, &dest, spec, &config);
            assert_result_matches(
                &result,
                want_global,
                &want_locals,
                &format!("TE {kernel} K={joint_k}"),
            );
        }
        // CTE joint dimension K = src + 2*dest + 1 via multivariate views,
        // histories=1, step=1; achievable K >= 4.
        for joint_k in 4..=32 {
            let dest_cols = (joint_k - 2) / 2;
            let src_cols = joint_k - 1 - 2 * dest_cols;
            let source = lcg_matrix(12, src_cols, 1100 + joint_k as u64);
            let dest = lcg_matrix(12, dest_cols, 1200 + joint_k as u64);
            let cond = lcg_matrix(12, 1, 1300 + joint_k as u64);
            let spec = EmbeddingSpec::cte(1, 1, 1, 1).unwrap();
            let result = conditional_transfer_entropy(
                source.view(),
                dest.view(),
                cond.view(),
                spec,
                &config,
                local_and_global(),
                WorkerPolicy::Serial,
            )
            .unwrap();
            let (want_global, want_locals) = manual_cte(&source, &dest, &cond, spec, &config);
            assert_result_matches(
                &result,
                want_global,
                &want_locals,
                &format!("CTE {kernel} K={joint_k}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Multivariate / arbitrary-arity MI and CMI
// ---------------------------------------------------------------------------

#[test]
fn runtime_mi_arbitrary_arity_and_multivariate_cmi() {
    for kernel in ["box", "gaussian"] {
        let config = cpu_config(kernel, 1.0);
        // MI arities 2..=5 with mixed variable dimensions.
        let dimension_sets: [&[usize]; 4] = [&[2, 3], &[2, 1, 2], &[1, 2, 1, 3], &[2, 1, 1, 2, 1]];
        for (idx, dims) in dimension_sets.iter().enumerate() {
            let variables: Vec<Array2<f64>> = dims
                .iter()
                .enumerate()
                .map(|(j, &cols)| lcg_matrix(24, cols, 1400 + idx as u64 * 20 + j as u64))
                .collect();
            let views: Vec<ArrayView2<'_, f64>> = variables.iter().map(|v| v.view()).collect();
            let result =
                mutual_information(&views, &config, local_and_global(), WorkerPolicy::Serial)
                    .unwrap();
            let (want_global, want_locals) = manual_mi(&variables, &config);
            assert_result_matches(
                &result,
                want_global,
                &want_locals,
                &format!("MI arity {} {kernel}", dims.len()),
            );
        }

        // 2 data variables (both 2D), 2D condition as one block.
        let x = lcg_matrix(24, 2, 1500);
        let y = lcg_matrix(24, 2, 1510);
        let cond2 = lcg_matrix(24, 2, 1520);
        let result = conditional_mutual_information(
            &[x.view(), y.view()],
            &[cond2.view()],
            &config,
            local_and_global(),
            WorkerPolicy::Serial,
        )
        .unwrap();
        let (want_global, want_locals) = manual_cmi(
            &[x.clone(), y.clone()],
            std::slice::from_ref(&cond2),
            &config,
        );
        assert_result_matches(
            &result,
            want_global,
            &want_locals,
            &format!("CMI 2x2D data/cond {kernel}"),
        );

        // 3 and 4 data variables, mixed 1D/2D data and condition blocks.
        for (variant, data_dims, cond_dims) in [
            (0u64, vec![2usize, 1, 2], vec![2usize]),
            (1, vec![1, 2, 1, 2], vec![1, 2]),
        ] {
            let data: Vec<Array2<f64>> = data_dims
                .iter()
                .enumerate()
                .map(|(j, &cols)| lcg_matrix(24, cols, 1600 + variant * 50 + j as u64))
                .collect();
            let cond: Vec<Array2<f64>> = cond_dims
                .iter()
                .enumerate()
                .map(|(j, &cols)| lcg_matrix(24, cols, 1700 + variant * 50 + j as u64))
                .collect();
            let data_views: Vec<ArrayView2<'_, f64>> = data.iter().map(|v| v.view()).collect();
            let cond_views: Vec<ArrayView2<'_, f64>> = cond.iter().map(|v| v.view()).collect();
            let result = conditional_mutual_information(
                &data_views,
                &cond_views,
                &config,
                local_and_global(),
                WorkerPolicy::Serial,
            )
            .unwrap();
            let (want_global, want_locals) = manual_cmi(&data, &cond, &config);
            assert_result_matches(
                &result,
                want_global,
                &want_locals,
                &format!("CMI {} data vars {kernel}", data_dims.len()),
            );
            // Multiple condition blocks must equal one concatenated condition
            // view with the same column order.
            if cond.len() > 1 {
                let cond_all = concat_columns(&cond);
                let single = conditional_mutual_information(
                    &data_views,
                    &[cond_all.view()],
                    &config,
                    local_and_global(),
                    WorkerPolicy::Serial,
                )
                .unwrap();
                assert_result_matches(
                    &single,
                    result.global,
                    result.local.as_ref().unwrap().as_slice().unwrap(),
                    &format!("CMI cond-block concat {kernel}"),
                );
            }
        }
    }
}

#[test]
fn runtime_matches_existing_const_wrappers_for_2var_mi_cmi() {
    let x = lcg_matrix(30, 1, 1800);
    let y = lcg_matrix(30, 1, 1810);
    let z = lcg_matrix(30, 1, 1820);
    for kernel in ["box", "gaussian"] {
        let config = cpu_config(kernel, 1.0);
        let mi = mutual_information(
            &[x.view(), y.view()],
            &config,
            local_and_global(),
            WorkerPolicy::Default,
        )
        .unwrap();
        let const_mi =
            new_kernel_mi!(&[x.clone(), y.clone()], kernel.to_string(), 1.0, 1, 1).global_value();
        assert_scalar_close(mi.global, const_mi, &format!("MI wrapper {kernel}"));

        let cmi = conditional_mutual_information(
            &[x.view(), y.view()],
            &[z.view()],
            &config,
            local_and_global(),
            WorkerPolicy::Default,
        )
        .unwrap();
        let const_cmi = new_kernel_cmi!(
            &[x.clone(), y.clone()],
            &z,
            kernel.to_string(),
            1.0,
            1,
            1,
            1
        )
        .global_value();
        assert_scalar_close(cmi.global, const_cmi, &format!("CMI wrapper {kernel}"));
    }
}

// ---------------------------------------------------------------------------
// TE / CTE histories, steps, multivariate embedding
// ---------------------------------------------------------------------------

#[test]
fn runtime_te_cte_histories_steps_and_multivariate_embedding_parity() {
    let source1 = lcg_matrix(28, 1, 1900);
    let dest1 = lcg_matrix(28, 1, 1910);
    let cond1 = lcg_matrix(28, 1, 1920);
    let source2 = lcg_matrix(28, 2, 1930);
    let dest2 = lcg_matrix(28, 2, 1940);
    let cond2 = lcg_matrix(28, 2, 1950);

    for kernel in ["box", "gaussian"] {
        let config = cpu_config(kernel, 1.0);
        // 1D histories/steps selected matrix.
        for (src_hist, dest_hist, step) in [(1, 1, 1), (2, 1, 2), (1, 3, 2), (3, 3, 1)] {
            let spec = EmbeddingSpec::te(src_hist, dest_hist, step).unwrap();
            for (source, dest) in [(&source1, &dest1), (&source2, &dest2)] {
                let result = transfer_entropy(
                    source.view(),
                    dest.view(),
                    spec,
                    &config,
                    local_and_global(),
                    WorkerPolicy::Serial,
                )
                .unwrap();
                let (want_global, want_locals) = manual_te(source, dest, spec, &config);
                assert_result_matches(
                    &result,
                    want_global,
                    &want_locals,
                    &format!(
                        "TE {kernel} hist=({src_hist},{dest_hist},{step}) cols={} ",
                        source.ncols()
                    ),
                );
                let rows = (source.nrows() - src_hist.max(dest_hist) * step).div_ceil(step);
                assert_eq!(result.local.as_ref().unwrap().len(), rows);
            }
        }
        // CTE histories/steps with 1D and multivariate inputs.
        for (src_hist, dest_hist, cond_hist, step) in
            [(1, 1, 1, 1), (2, 2, 2, 1), (3, 1, 2, 2), (2, 3, 2, 2)]
        {
            let spec = EmbeddingSpec::cte(src_hist, dest_hist, cond_hist, step).unwrap();
            for ((source, dest), cond) in
                [((&source1, &dest1), &cond1), ((&source2, &dest2), &cond2)]
            {
                let result = conditional_transfer_entropy(
                    source.view(),
                    dest.view(),
                    cond.view(),
                    spec,
                    &config,
                    local_and_global(),
                    WorkerPolicy::Serial,
                )
                .unwrap();
                let (want_global, want_locals) = manual_cte(source, dest, cond, spec, &config);
                assert_result_matches(
                    &result,
                    want_global,
                    &want_locals,
                    &format!(
                        "CTE {kernel} hist=({src_hist},{dest_hist},{cond_hist},{step}) cols={}",
                        source.ncols()
                    ),
                );
                let rows =
                    (source.nrows() - src_hist.max(dest_hist).max(cond_hist) * step).div_ceil(step);
                assert_eq!(result.local.as_ref().unwrap().len(), rows);
            }
        }
    }
}

#[test]
fn runtime_matches_existing_const_te_cte_wrappers() {
    let source = lcg_matrix(32, 1, 1960);
    let dest = lcg_matrix(32, 1, 1970);
    let cond = lcg_matrix(32, 1, 1980);
    for kernel in ["box", "gaussian"] {
        let config = cpu_config(kernel, 1.0);
        let spec = EmbeddingSpec::te(1, 1, 1).unwrap();
        let te = transfer_entropy(
            source.view(),
            dest.view(),
            spec,
            &config,
            local_and_global(),
            WorkerPolicy::Default,
        )
        .unwrap();
        let const_te = new_kernel_te!(&source, &dest, 1, 1, 1, 1, 1, kernel.to_string(), 1.0);
        assert_scalar_close(
            te.global,
            const_te.global_value(),
            &format!("TE wrapper global {kernel}"),
        );
        assert_locals_close(
            te.local.as_ref().unwrap(),
            const_te.local_values().as_slice().unwrap(),
            &format!("TE wrapper locals {kernel}"),
        );

        let cte_spec = EmbeddingSpec::cte(1, 1, 1, 1).unwrap();
        let cte = conditional_transfer_entropy(
            source.view(),
            dest.view(),
            cond.view(),
            cte_spec,
            &config,
            local_and_global(),
            WorkerPolicy::Default,
        )
        .unwrap();
        let const_cte = new_kernel_cte!(
            &source,
            &dest,
            &cond,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            kernel.to_string(),
            1.0
        );
        assert_scalar_close(
            cte.global,
            const_cte.global_value(),
            &format!("CTE wrapper global {kernel}"),
        );
        assert_locals_close(
            cte.local.as_ref().unwrap(),
            const_cte.local_values().as_slice().unwrap(),
            &format!("CTE wrapper locals {kernel}"),
        );
    }
}

#[test]
fn runtime_te_ignores_cond_hist_and_global_only_omits_locals() {
    let source = lcg_matrix(20, 1, 2000);
    let dest = lcg_matrix(20, 1, 2010);
    let config = cpu_config("box", 1.0);
    let spec = EmbeddingSpec::te(2, 1, 2).unwrap();
    let with_ignored = EmbeddingSpec {
        src_hist: 2,
        dest_hist: 1,
        cond_hist: 7,
        step: 2,
    };
    let a = transfer_entropy(
        source.view(),
        dest.view(),
        spec,
        &config,
        local_and_global(),
        WorkerPolicy::Default,
    )
    .unwrap();
    let b = transfer_entropy(
        source.view(),
        dest.view(),
        with_ignored,
        &config,
        local_and_global(),
        WorkerPolicy::Default,
    )
    .unwrap();
    assert_result_matches(
        &b,
        a.global,
        a.local.as_ref().unwrap().as_slice().unwrap(),
        "TE TE ignores cond_hist",
    );
    let global_only = transfer_entropy(
        source.view(),
        dest.view(),
        spec,
        &config,
        OutputRequest::GlobalOnly,
        WorkerPolicy::Default,
    )
    .unwrap();
    assert!(global_only.local.is_none());
    assert_scalar_close(global_only.global, a.global, "TE global-only");
}

// ---------------------------------------------------------------------------
// Borrowed strided / column-sliced views
// ---------------------------------------------------------------------------

#[test]
fn runtime_accepts_strided_and_column_sliced_views() {
    let base = lcg_matrix(32, 5, 2300);
    let column_slice = base.slice(s![.., 1..4]);
    let reversed_rows = base.slice(s![..;-1, 0..2]);
    let row_strided = base.slice(s![1..;2, 2..5]);
    assert!(!column_slice.is_standard_layout());
    assert!(!reversed_rows.is_standard_layout());
    assert!(!row_strided.is_standard_layout());

    for kernel in ["box", "gaussian"] {
        let config = cpu_config(kernel, 1.0);
        for (name, view) in [
            ("column_slice", column_slice),
            ("reversed_rows", reversed_rows),
            ("row_strided", row_strided),
        ] {
            let got = entropy(&[view], &config, local_and_global(), WorkerPolicy::Serial).unwrap();
            let owned = view.to_owned();
            let (want_global, want_locals) = manual_entropy(&owned, &config);
            assert_result_matches(
                &got,
                want_global,
                &want_locals,
                &format!("strided entropy {name} {kernel}"),
            );
        }

        // MI over two non-contiguous column-sliced views of the same base.
        let x = base.slice(s![.., 0..1]);
        let y = base.slice(s![.., 2..4]);
        assert!(!x.is_standard_layout());
        assert!(!y.is_standard_layout());
        let mi =
            mutual_information(&[x, y], &config, local_and_global(), WorkerPolicy::Serial).unwrap();
        let (want_global, want_locals) = manual_mi(&[x.to_owned(), y.to_owned()], &config);
        assert_result_matches(
            &mi,
            want_global,
            &want_locals,
            &format!("strided MI {kernel}"),
        );

        // Cross with a row-strided P query view and a column-sliced Q model
        // view; both are non-standard layouts with different row counts.
        let p_view = base.slice(s![..;2, 1..4]);
        let q_view = base.slice(s![.., 0..3]);
        assert!(!p_view.is_standard_layout());
        assert!(!q_view.is_standard_layout());
        let got = cross_entropy(&[p_view], &[q_view], &config, WorkerPolicy::Serial).unwrap();
        let want = cross_const(&p_view.to_owned(), &q_view.to_owned(), &config);
        assert_scalar_close(got.global, want, &format!("strided cross {kernel}"));
        assert!(got.local.is_none());
    }
}

// ---------------------------------------------------------------------------
// Worker policies
// ---------------------------------------------------------------------------

#[test]
fn runtime_worker_policies_are_equivalent() {
    let data = lcg_matrix(180, 2, 2100);
    let config = cpu_config("box", 0.8);
    let serial = entropy(
        &[data.view()],
        &config,
        local_and_global(),
        WorkerPolicy::Serial,
    )
    .unwrap();
    for policy in [
        WorkerPolicy::Default,
        WorkerPolicy::Serial,
        WorkerPolicy::Threads(1),
        WorkerPolicy::Threads(2),
    ] {
        let got = entropy(&[data.view()], &config, local_and_global(), policy).unwrap();
        assert_result_matches(
            &got,
            serial.global,
            serial.local.as_ref().unwrap().as_slice().unwrap(),
            &format!("worker policy {policy:?}"),
        );
    }
    // Cross also follows the worker policy path.
    let p = lcg_matrix(120, 2, 2110);
    let q = lcg_matrix(180, 2, 2120);
    let serial_cross =
        cross_entropy(&[p.view()], &[q.view()], &config, WorkerPolicy::Serial).unwrap();
    for policy in [
        WorkerPolicy::Default,
        WorkerPolicy::Threads(1),
        WorkerPolicy::Threads(2),
    ] {
        let got = cross_entropy(&[p.view()], &[q.view()], &config, policy).unwrap();
        assert_scalar_close(
            got.global,
            serial_cross.global,
            &format!("cross worker policy {policy:?}"),
        );
    }
    assert!(matches!(
        entropy(
            &[data.view()],
            &config,
            local_and_global(),
            WorkerPolicy::Threads(0)
        ),
        Err(KernelError::InvalidWorkers { workers: 0 })
    ));
}

#[cfg(feature = "parallel")]
#[test]
fn runtime_parallel_pools_match_serial_above_threshold() {
    // N >= PARALLEL_DENSITY_MIN_QUERIES (512) exercises the query-parallel
    // chunked path under Default and Threads(2); Serial must take the
    // sequential path. All produce identical results.
    let data = lcg_matrix(600, 2, 2200);
    let config = cpu_config("box", 0.5);
    let serial = entropy(
        &[data.view()],
        &config,
        local_and_global(),
        WorkerPolicy::Serial,
    )
    .unwrap();
    for policy in [
        WorkerPolicy::Default,
        WorkerPolicy::Threads(1),
        WorkerPolicy::Threads(2),
        WorkerPolicy::Threads(3),
    ] {
        let got = entropy(&[data.view()], &config, local_and_global(), policy).unwrap();
        assert_result_matches(
            &got,
            serial.global,
            serial.local.as_ref().unwrap().as_slice().unwrap(),
            &format!("parallel worker policy {policy:?}"),
        );
    }
}

// ---------------------------------------------------------------------------
// GPU feature integration
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu")]
const GPU_RUNTIME_SIZE: usize = 6000; // above both GPU dispatch gates

#[cfg(feature = "gpu")]
fn gpu_config(kind: &str, bandwidth: f64) -> KernelConfig {
    KernelConfig::new(KernelKind::parse(kind).unwrap(), bandwidth).unwrap()
}

#[cfg(feature = "gpu")]
fn assert_runtime_gpu_matches_cpu(name: &str, gpu: &MeasureResult, cpu: &MeasureResult) {
    let gpu_locals = gpu.local.as_ref().expect("GPU locals requested");
    let cpu_locals = cpu.local.as_ref().expect("CPU locals requested");
    assert_eq!(
        gpu_locals.len(),
        cpu_locals.len(),
        "{name}: length mismatch"
    );
    assert!(
        gpu_locals.iter().all(|value| value.is_finite()),
        "{name}: GPU produced non-finite locals"
    );

    // GPU density arithmetic is f32; match the tolerance used by the core GPU
    // parity suite.
    let epsilon = 1e-3;
    let max_relative = 1e-2;
    let allowed = epsilon + max_relative * cpu.global.abs();
    assert!(
        (gpu.global - cpu.global).abs() <= allowed,
        "{name}: global mismatch GPU {} vs CPU {} (allowed {allowed})",
        gpu.global,
        cpu.global
    );

    let sample_size = gpu_locals.len().min(10);
    let step = (gpu_locals.len() / sample_size.max(1)).max(1);
    for i in (0..gpu_locals.len()).step_by(step) {
        if gpu_locals[i].abs() > 1e-6 && cpu_locals[i].abs() > 1e-6 {
            let allowed = epsilon + max_relative * cpu_locals[i].abs();
            assert!(
                (gpu_locals[i] - cpu_locals[i]).abs() <= allowed,
                "{name}: local mismatch at {i}: GPU {} vs CPU {} (allowed {allowed})",
                gpu_locals[i],
                cpu_locals[i]
            );
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn runtime_gpu_feature_small_n_falls_back_to_cpu() {
    // Below the adaptive GPU gates, a GPU-eligible config (force_cpu=false)
    // must still take the CPU path of try_kde_probability_density.
    let data = lcg_matrix(40, 2, 2400);
    for kernel in ["box", "gaussian"] {
        let gpu_eligible = gpu_config(kernel, 1.0);
        let forced_cpu = cpu_config(kernel, 1.0);
        assert!(!gpu_eligible.force_cpu);
        let fallback = entropy(
            &[data.view()],
            &gpu_eligible,
            local_and_global(),
            WorkerPolicy::Default,
        )
        .unwrap();
        let cpu = entropy(
            &[data.view()],
            &forced_cpu,
            local_and_global(),
            WorkerPolicy::Serial,
        )
        .unwrap();
        assert_result_matches(
            &fallback,
            cpu.global,
            cpu.local.as_ref().unwrap().as_slice().unwrap(),
            &format!("GPU feature small-N fallback {kernel}"),
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn runtime_gpu_eligible_entropy_matches_forced_cpu() {
    assert_hardware_gpu_adapter();
    let data = lcg_matrix(GPU_RUNTIME_SIZE, 1, 2410);
    for kernel in ["box", "gaussian"] {
        let gpu_eligible = gpu_config(kernel, 1.0);
        let forced_cpu = cpu_config(kernel, 1.0);
        let gpu = entropy(
            &[data.view()],
            &gpu_eligible,
            local_and_global(),
            WorkerPolicy::Default,
        )
        .unwrap();
        let cpu = entropy(
            &[data.view()],
            &forced_cpu,
            local_and_global(),
            WorkerPolicy::Default,
        )
        .unwrap();
        assert_runtime_gpu_matches_cpu(&format!("runtime entropy {kernel}"), &gpu, &cpu);
    }
}

#[cfg(all(feature = "gpu", feature = "parallel"))]
#[test]
fn runtime_parallel_gpu_worker_policies_match_forced_cpu() {
    assert_hardware_gpu_adapter();
    let data = lcg_matrix(GPU_RUNTIME_SIZE, 1, 2420);
    for kernel in ["box", "gaussian"] {
        let gpu_eligible = gpu_config(kernel, 1.0);
        let forced_cpu = cpu_config(kernel, 1.0);
        let cpu = entropy(
            &[data.view()],
            &forced_cpu,
            local_and_global(),
            WorkerPolicy::Serial,
        )
        .unwrap();
        for policy in [
            WorkerPolicy::Default,
            WorkerPolicy::Serial,
            WorkerPolicy::Threads(2),
        ] {
            let gpu = entropy(&[data.view()], &gpu_eligible, local_and_global(), policy).unwrap();
            assert_runtime_gpu_matches_cpu(
                &format!("runtime parallel+gpu {kernel} {policy:?}"),
                &gpu,
                &cpu,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Extreme-scale Gaussian bandwidth scaling parity
// ---------------------------------------------------------------------------

#[test]
fn runtime_extreme_scale_gaussian_matches_python_across_worker_policies() {
    let x = Array2::from_shape_vec((4, 1), vec![0.0, 1.0e100, 2.0e100, 3.0e100]).unwrap();
    let cfg = cpu_config("gaussian", 1.0e100);
    let expected_local = 461.6913699438968;
    for policy in [
        WorkerPolicy::Default,
        WorkerPolicy::Serial,
        WorkerPolicy::Threads(1),
        WorkerPolicy::Threads(2),
    ] {
        let result = entropy(&[x.view()], &cfg, local_and_global(), policy).unwrap();
        assert_result_matches(
            &result,
            expected_local,
            &[expected_local; 4],
            &format!("runtime extreme 1-D gaussian {policy:?}"),
        );
    }

    // Query-only cross-entropy on the same extreme-scale Q model.
    let p = Array2::from_shape_vec((4, 1), vec![0.0, 0.5e100, 1.0e100, 5.0e100]).unwrap();
    for policy in [
        WorkerPolicy::Default,
        WorkerPolicy::Serial,
        WorkerPolicy::Threads(2),
    ] {
        let cross = cross_entropy(&[p.view()], &[x.view()], &cfg, policy).unwrap();
        assert_scalar_close(
            cross.global,
            expected_local,
            &format!("runtime extreme 1-D gaussian cross {policy:?}"),
        );
        assert!(cross.local.is_none());
    }

    // Rank-reduced 2-D large-scale Gaussian parity.
    let rank1 = Array2::from_shape_vec(
        (4, 2),
        vec![
            0.0, 0.0, 1.0e100, 1.0e100, 2.0e100, 2.0e100, 3.0e100, 3.0e100,
        ],
    )
    .unwrap();
    let rank1_result = entropy(
        &[rank1.view()],
        &cfg,
        local_and_global(),
        WorkerPolicy::Default,
    )
    .unwrap();
    assert_result_matches(
        &rank1_result,
        462.0379435341768,
        &[462.0379435341768; 4],
        "runtime extreme rank-reduced 2-D gaussian",
    );

    // Full-rank 2-D normalization overflow: Python density/entropy are 0.0.
    let overflow = Array2::from_shape_vec(
        (4, 2),
        vec![
            0.0, 0.0, 1.0e100, 2.0e100, 2.0e100, 1.0e100, 3.0e100, 3.0e100,
        ],
    )
    .unwrap();
    let overflow_result = entropy(
        &[overflow.view()],
        &cfg,
        local_and_global(),
        WorkerPolicy::Default,
    )
    .unwrap();
    assert_result_matches(
        &overflow_result,
        0.0,
        &[0.0; 4],
        "runtime extreme 2-D gaussian overflow",
    );
    let overflow_cross = cross_entropy(
        &[overflow.view()],
        &[overflow.view()],
        &cfg,
        WorkerPolicy::Default,
    )
    .unwrap();
    assert_eq!(overflow_cross.global, 0.0);
}

#[cfg(feature = "gpu")]
#[test]
fn runtime_extreme_scale_gaussian_gpu_eligible_falls_back_to_cpu() {
    // Above the Gaussian GPU gate, extreme-scale normalization/whitened values
    // exceed f32 range; the GPU job is declined and the CPU f64 result is used.
    let mut data = Vec::with_capacity(1200);
    for i in 0..300 {
        for &x in &[0.0, 1.0e100, 2.0e100, 3.0e100] {
            data.push(x + i as f64 * 1.0e94);
        }
    }
    let data = Array2::from_shape_vec((1200, 1), data).unwrap();
    let gpu_eligible = gpu_config("gaussian", 1.0e100);
    let forced_cpu = cpu_config("gaussian", 1.0e100);
    let via_gpu = entropy(
        &[data.view()],
        &gpu_eligible,
        local_and_global(),
        WorkerPolicy::Default,
    )
    .unwrap();
    let via_cpu = entropy(
        &[data.view()],
        &forced_cpu,
        local_and_global(),
        WorkerPolicy::Serial,
    )
    .unwrap();
    assert!(via_cpu.global.is_finite());
    assert_result_matches(
        &via_gpu,
        via_cpu.global,
        via_cpu.local.as_ref().unwrap().as_slice().unwrap(),
        "runtime extreme gpu fallback",
    );
}
