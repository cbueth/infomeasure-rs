// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Kernel Density Estimation for Entropy Calculation
//!
//! This module implements entropy estimation using kernel density estimation (KDE) techniques.
//! KDE is a non-parametric way to estimate the probability density function of a random variable,
//! which is then used to calculate differential entropy.
//!
//! ## Theoretical Background
//!
//! The differential entropy of a continuous random variable X is defined as:
//!
//! H(X) = -∫ f(x) log(f(x)) dx
//!
//! where f(x) is the probability density function (PDF) of X.
//!
//! In practice, we don't know the true PDF, so we estimate it using kernel density estimation:
//!
//! f̂(x) = (1/Nh^d) ∑ K((x - x_i)/h)
//!
//! where:
//! - N is the number of data points
//! - h is the bandwidth parameter
//! - d is the dimensionality of the data
//! - K is the kernel function
//! - x_i are the observed data points
//!
//! The entropy is then estimated as:
//!
//! Ĥ(X) = -(1/N) ∑ log(f̂(x_i))
//!
//! ## Supported Kernel Types
//!
//! This implementation supports two types of kernels:
//!
//! 1. **Box Kernel**: A uniform kernel where all points within a certain distance contribute equally.
//!    Simple and computationally efficient, but can produce discontinuities.
//!
//! 2. **Gaussian Kernel**: A smooth kernel based on the normal distribution. Provides smoother
//!    density estimates but is more computationally intensive. The Gaussian kernel implementation
//!    now uses the full covariance matrix of the data, matching the behavior of scipy.stats.gaussian_kde
//!    exactly. This accounts for correlations between dimensions.
//!
//! ## Bandwidth Selection
//!
//! The bandwidth parameter (h) controls the smoothness of the density estimate:
//! - Small bandwidth: More detail but potentially noisy (high variance)
//! - Large bandwidth: Smoother but potentially over-smoothed (high bias)
//!
//! Choosing an appropriate bandwidth is crucial for accurate entropy estimation.
//!
//! ## Implementation Details
//!
//! The box kernel uses a KD-tree for exact inclusive Chebyshev ball counts.
//! The Gaussian kernel evaluates the full whitened Gaussian sum without
//! truncation, with Python-compatible covariance rank reduction and full
//! covariance/bandwidth scaling to match scipy.stats.gaussian_kde.
//!
//! ## Exponential evaluation
//!
//! The Gaussian kernel density sums `exp(-0.5·d_M²)`. By default the platform
//! `exp` is used — on modern x86-64 and Apple Silicon the optimised `libm`/glibc
//! `exp` is faster than a scalar inlined polynomial approximation. For targets
//! with a slow or minimal `libm` `exp` (embedded, soft-float, no-FMA CPUs), the
//! following self-contained technique can be reproduced in a few lines: reduce
//! `x` to `2^(x·log2e) = 2^n · 2^f` with `n = round(x·log2e)`, `f ∈ [-0.5, 0.5)`,
//! evaluate `2^f` with a degree-12 Taylor polynomial about 0 (coefficients
//! `(ln 2)^k / k!`), and scale by `2^n` via exponent-bit manipulation (an exact
//! power of two). This yields ~1e-14 relative error, far inside the 1e-12
//! Gaussian-kernel parity tolerance. (A former `fast_exp` feature flag was
//! removed in 0.4.0 — it was not faster than the platform `exp` on optimised
//! targets and its crude approximation failed the parity suite.)
//!
//! ## GPU Acceleration
//!
//! When compiled with the `gpu` feature flag, this implementation can use GPU
//! acceleration for both Gaussian and Box kernel calculations, providing significant
//! performance improvements for large datasets:
//!
//! - **Gaussian Kernel**: GPU acceleration is used for datasets with 1200 or more points,
//!   providing speedups of up to 340x for large datasets. Both CPU and GPU evaluate the
//!   full Gaussian sum (no truncation); GPU computes in f32.
//!
//! - **Box Kernel**: GPU acceleration is used for datasets with 4000 or more points,
//!   providing speedups of up to 37x for large datasets. For smaller datasets, the CPU
//!   implementation is faster due to the overhead of GPU setup.
//!
//! These are the built-in defaults for integrated GPUs; discrete cards engage earlier
//! (1000 points for both kernels). All gates can be tuned per machine with
//! `INFOMEASURE_GPU_MIN_GAUSSIAN` and `INFOMEASURE_GPU_MIN_BOX`.

use crate::estimators::approaches::common_nd::KdTreeKernel;
use crate::estimators::doc_macros::doc_snippets;
#[cfg(feature = "gpu")]
use crate::estimators::gpu::BatchJob;
use crate::estimators::traits::{
    ConditionalMutualInformationEstimator, ConditionalTransferEntropyEstimator,
    MutualInformationEstimator, TransferEntropyEstimator,
};
use crate::estimators::traits::{
    CrossEntropy, GlobalValue, JointEntropy, LocalValues, OptionalLocalValues,
};
use crate::estimators::utils::te_slicing::{cte_observations_const, te_observations_const};
use std::fmt;

use kiddo::Chebyshev;
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate};
use ndarray_linalg::{Cholesky, Eigh, UPLO};
use ndarray_stats::CorrelationExt;

/// Structured errors returned by fallible kernel estimator construction and
/// evaluation. No user-supplied input should panic; invalid data, configuration
/// or degenerate Gaussian covariance is reported through this type instead.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum KernelError {
    /// Bandwidth must be a finite positive number.
    InvalidBandwidth {
        /// The rejected bandwidth value.
        bandwidth: f64,
    },
    /// Only `"box"` and `"gaussian"` (case-insensitive) kernels are supported.
    UnsupportedKernel {
        /// The rejected kernel name.
        kernel_type: String,
    },
    /// The input data has no samples.
    EmptyData,
    /// The Gaussian kernel needs at least two samples to estimate covariance.
    TooFewSamples {
        /// Number of samples supplied.
        n_samples: usize,
        /// Minimum required number of samples.
        minimum: usize,
    },
    /// The data dimensionality does not match the estimator's `K` parameter.
    DimensionMismatch {
        /// Dimensionality expected by the estimator.
        expected: usize,
        /// Dimensionality actually supplied.
        actual: usize,
    },
    /// A data or query value is NaN or infinite.
    NonFiniteInput {
        /// Row index of the offending value.
        row: usize,
        /// Column index of the offending value.
        column: usize,
    },
    /// The Gaussian covariance has no eigenvalue above the rank threshold
    /// (`1e-10`), e.g. all-constant data or a constant one-dimensional sample.
    EffectiveRankZero,
    /// Covariance or eigendecomposition calculation failed.
    CovarianceFailed {
        /// Underlying numerical failure detail.
        detail: String,
    },
    /// Cholesky factorization of the scaled covariance failed.
    CholeskyFailed {
        /// Underlying numerical failure detail.
        detail: String,
    },
    /// A query call was given zero points.
    EmptyQueryPoints,
    /// The runtime-dimensional API supports dimensions `1..=32` per density
    /// space; the requested space has more columns.
    UnsupportedDimension {
        /// Total number of columns in the rejected density space.
        dimension: usize,
    },
    /// A worker policy requested an invalid worker count (`0`).
    InvalidWorkers {
        /// Rejected worker count.
        workers: usize,
    },
    /// Building or entering a scoped Rayon worker pool failed.
    WorkerPoolFailed {
        /// Requested worker count.
        workers: usize,
        /// Underlying thread-pool construction detail.
        detail: String,
    },
    /// The Gaussian eigenvalue threshold must be finite and non-negative.
    InvalidEigenThreshold {
        /// Rejected threshold value.
        threshold: f64,
    },
    /// A variable/condition group supplied fewer non-empty blocks than required.
    TooFewVariables {
        /// Minimum number of blocks required.
        minimum: usize,
        /// Number of blocks actually supplied.
        actual: usize,
    },
    /// One input block has zero columns.
    EmptyColumns {
        /// Index of the offending block within its group.
        block: usize,
    },
    /// Input blocks or time series have mismatched sample counts.
    RowCountMismatch {
        /// Row count of the first block.
        expected: usize,
        /// Row count of the mismatching block.
        actual: usize,
    },
    /// Embedding histories or step size are not positive.
    InvalidHistory {
        /// Requested source history length.
        src_hist: usize,
        /// Requested destination history length.
        dest_hist: usize,
        /// Requested condition history length.
        cond_hist: usize,
        /// Requested step size.
        step: usize,
    },
    /// Embedding delay/row arithmetic overflowed `usize`.
    HistoryOverflow,
    /// Embedded space dimension arithmetic overflowed `usize`.
    DimensionOverflow,
    /// The embedding delay is not smaller than the time-series length.
    HistoryTooLong {
        /// Number of available samples.
        n_samples: usize,
        /// Required delay `max(history) * step`.
        max_delay: usize,
    },
    /// Internal column-plan indexing fell outside validated bounds.
    IndexOutOfBounds {
        /// Offending row index.
        row: usize,
        /// Offending column index.
        column: usize,
    },
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBandwidth { bandwidth } => write!(
                f,
                "bandwidth must be a finite positive number, got {bandwidth}"
            ),
            Self::UnsupportedKernel { kernel_type } => write!(
                f,
                "unsupported kernel type: {kernel_type}. Use 'gaussian' or 'box'."
            ),
            Self::EmptyData => write!(f, "kernel estimator requires non-empty data"),
            Self::TooFewSamples { n_samples, minimum } => write!(
                f,
                "Gaussian kernel requires at least {minimum} samples, got {n_samples}"
            ),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "expected {expected} dimensions, got {actual} columns")
            }
            Self::NonFiniteInput { row, column } => {
                write!(f, "non-finite input value at row {row}, column {column}")
            }
            Self::EffectiveRankZero => write!(
                f,
                "Gaussian covariance has effective rank zero (all eigenvalues <= 1e-10); \
                 data are constant or degenerate"
            ),
            Self::CovarianceFailed { detail } => {
                write!(f, "Gaussian covariance calculation failed: {detail}")
            }
            Self::CholeskyFailed { detail } => {
                write!(
                    f,
                    "Gaussian covariance Cholesky factorization failed: {detail}"
                )
            }
            Self::EmptyQueryPoints => write!(f, "query points must not be empty"),
            Self::UnsupportedDimension { dimension } => write!(
                f,
                "kernel runtime API supports 1..=32 dimensions per space, got {dimension}"
            ),
            Self::InvalidWorkers { workers } => {
                write!(f, "kernel worker count must be at least 1, got {workers}")
            }
            Self::WorkerPoolFailed { workers, detail } => write!(
                f,
                "failed to create scoped worker pool with {workers} workers: {detail}"
            ),
            Self::InvalidEigenThreshold { threshold } => write!(
                f,
                "Gaussian eigenvalue threshold must be finite and non-negative, got {threshold}"
            ),
            Self::TooFewVariables { minimum, actual } => write!(
                f,
                "kernel runtime requires at least {minimum} variable block(s), got {actual}"
            ),
            Self::EmptyColumns { block } => {
                write!(f, "kernel input block {block} has zero columns")
            }
            Self::RowCountMismatch { expected, actual } => write!(
                f,
                "input row counts must match: expected {expected}, got {actual}"
            ),
            Self::InvalidHistory {
                src_hist,
                dest_hist,
                cond_hist,
                step,
            } => write!(
                f,
                "history lengths and step size must be positive integers \
                 (src_hist={src_hist}, dest_hist={dest_hist}, cond_hist={cond_hist}, step={step})"
            ),
            Self::HistoryOverflow => write!(f, "embedding history/step arithmetic overflowed"),
            Self::DimensionOverflow => write!(f, "embedded dimension arithmetic overflowed"),
            Self::HistoryTooLong {
                n_samples,
                max_delay,
            } => write!(
                f,
                "embedding history demands max_delay={max_delay} but only {n_samples} samples are available"
            ),
            Self::IndexOutOfBounds { row, column } => write!(
                f,
                "kernel column plan index ({row}, {column}) is out of bounds"
            ),
        }
    }
}

impl std::error::Error for KernelError {}

/// Rank-reduced Gaussian model state for data whose scaled covariance is
/// singular according to the Python reference's absolute eigenvalue threshold.
///
/// The reference computes the uncentred-by-bandwidth covariance (ddof=1),
/// retains eigenvectors with eigenvalues strictly greater than `1e-10`, projects
/// data/queries onto that subspace, and evaluates a Gaussian KDE in the projected
/// coordinates. `projection` is the row-major `effective_dim × K` matrix of
/// retained eigenvectors (`z = projection * x`); `projected_cholesky` is the
/// row-major lower Cholesky factor of the **unscaled** projected covariance.
/// Bandwidth is applied separately during whitening (`rhs / bandwidth` before
/// the triangular solve) and in `normalization_factor`, matching
/// `scipy.stats.gaussian_kde`'s decomposition of `L_h = L_0 * h`.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianTransform<const K: usize> {
    /// Effective dimensionality after dropping eigenvalues <= 1e-10.
    pub effective_dim: usize,
    /// Row-major `effective_dim × K` projection matrix.
    pub projection: Vec<f64>,
    /// Mean of projected data; entries `>= effective_dim` are zero.
    pub projected_mean: [f64; K],
    /// Row-major `effective_dim × effective_dim` lower Cholesky factor of the
    /// unscaled projected covariance.
    pub projected_cholesky: Vec<f64>,
    /// `(2π)^(effective_dim/2) * prod(diag(projected_cholesky) * bandwidth)`.
    /// May be `+inf` when the product overflows to a zero-density model (as in
    /// Python) or `0.0` when it underflows.
    pub normalization_factor: f64,
}

type CteObservations = (Array2<f64>, Array2<f64>, Array2<f64>, Array2<f64>);

/// Default absolute covariance-eigenvalue threshold matching the Python
/// reference (`1e-10`). Shared by the const-K engine and the runtime API
/// (re-exported as `kernel::runtime::DEFAULT_GAUSSIAN_EIGEN_THRESHOLD`).
pub const DEFAULT_GAUSSIAN_EIGEN_THRESHOLD: f64 = 1.0e-10;

/// Prepared Gaussian kernel state produced by full-rank or rank-reduced models.
struct GaussianParts<const K: usize> {
    cholesky_factor: Option<Vec<f64>>,
    whitened_points: Option<Vec<[f64; K]>>,
    gaussian_transform: Option<GaussianTransform<K>>,
    max_eigenvalue: f64,
}

fn validate_bandwidth(bandwidth: f64) -> Result<(), KernelError> {
    if bandwidth.is_finite() && bandwidth > 0.0 {
        Ok(())
    } else {
        Err(KernelError::InvalidBandwidth { bandwidth })
    }
}

fn normalize_kernel_type(kernel_type: &str) -> Result<String, KernelError> {
    let normalized = kernel_type.to_lowercase();
    match normalized.as_str() {
        "box" | "gaussian" => Ok(normalized),
        _ => Err(KernelError::UnsupportedKernel {
            kernel_type: kernel_type.to_string(),
        }),
    }
}

/// Validates a kernel bandwidth/kernel-type pair and returns the normalized
/// kernel name. Shared by kernel constructors and composite measures that need
/// to reject invalid kernel configuration before inspecting data.
pub(crate) fn validate_kernel_config(
    bandwidth: f64,
    kernel_type: &str,
) -> Result<String, KernelError> {
    validate_bandwidth(bandwidth)?;
    normalize_kernel_type(kernel_type)
}

fn densities_to_local_entropy(densities: Array1<f64>, preserve_nan: bool) -> Array1<f64> {
    // Python reference: zero densities are replaced by NaN before `-log`,
    // then NaN local contributions (including NaN densities from degenerate
    // underflow) are mapped to 0. Deferred-invalid compatibility estimators
    // keep NaN locals instead so their invalid state remains observable.
    densities.mapv(|d| {
        if d.is_nan() {
            if preserve_nan { f64::NAN } else { 0.0 }
        } else if d > 0.0 {
            -d.ln()
        } else {
            0.0
        }
    })
}

/// Safely concatenate columns of frames after validating matching non-empty
/// rows and non-zero columns. Returns `None` instead of panicking on invalid
/// user inputs.
fn concatenate_columns(parts: &[ArrayView2<'_, f64>]) -> Option<Array2<f64>> {
    let first = parts.first()?;
    let rows = first.nrows();
    if rows == 0 || parts.iter().any(|p| p.nrows() != rows || p.ncols() == 0) {
        return None;
    }
    concatenate(Axis(1), parts).ok()
}

/// Checks that every `(Array2, expected_columns)` frame shares a non-empty
/// row count and has the required column count.
fn validate_frames(frames: &[(&Array2<f64>, usize)]) -> Option<usize> {
    let (first, _) = frames.first()?;
    let rows = first.nrows();
    if rows == 0 {
        return None;
    }
    if frames
        .iter()
        .any(|(frame, expected_cols)| frame.nrows() != rows || frame.ncols() != *expected_cols)
    {
        return None;
    }
    Some(rows)
}

/// Returns true when any density array is missing rows, has a mismatched
/// length, or contains a propagated NaN from a deferred validation error.
fn density_invalid(density: &Array1<f64>, expected_len: usize) -> bool {
    expected_len == 0 || density.len() != expected_len || density.iter().any(|v| v.is_nan())
}

fn densities_invalid(densities: &[&Array1<f64>], expected_len: usize) -> bool {
    densities
        .iter()
        .any(|density| density_invalid(density, expected_len))
}

fn nan_vector(len: usize) -> Array1<f64> {
    Array1::from_elem(len, f64::NAN)
}

/// Mean of local values, returning NaN rather than panicking on empty invalid
/// estimator output.
fn mean_or_nan(local_values: &Array1<f64>) -> f64 {
    if local_values.is_empty() {
        f64::NAN
    } else {
        local_values.mean().unwrap_or(f64::NAN)
    }
}

/// Forward substitution solving `L y = rhs` for a lower-triangular `dim × dim`
/// matrix with row stride `stride`. Returns a structured error instead of
/// dividing by a zero/non-finite diagonal.
fn forward_solve(
    l: &[f64],
    stride: usize,
    dim: usize,
    rhs: &[f64],
    out: &mut [f64],
) -> Result<(), KernelError> {
    for i in 0..dim {
        let base = i * stride;
        let diag = l[base + i];
        if !diag.is_finite() || diag == 0.0 {
            return Err(KernelError::CholeskyFailed {
                detail: format!("zero or non-finite Cholesky diagonal at index {i}"),
            });
        }
        let mut sum = 0.0;
        for j in 0..i {
            sum += l[base + j] * out[j];
        }
        out[i] = (rhs[i] - sum) / diag;
    }
    Ok(())
}

/// Density normalization factor from `dim` positive diagonal entries:
///
/// `(2π)^(dim/2) * prod_i (diag_i * bandwidth)`
///
/// Each diagonal is scaled by the bandwidth before accumulation, matching
/// `scipy.stats.gaussian_kde`'s `L_h = L_0 * h` decomposition and avoiding
/// premature overflow/underflow of `bandwidth^dim` or of an unscaled partial
/// product. If the direct product still leaves the f64 range mid-accumulation
/// (e.g. highly anisotropic diagonals), a log-space fallback computes the
/// final product without intermediate overflow/underflow.
///
/// Returns `None` if a diagonal is non-positive/non-finite, `Some(+inf)` when
/// the final product overflows (zero-density model in Python), and `Some(0.0)`
/// when it underflows.
fn gaussian_normalization_from_diagonals(
    diagonals: impl Iterator<Item = f64>,
    dim: usize,
    bandwidth: f64,
) -> Option<f64> {
    let mut det_l = 1.0;
    let mut log_det = 0.0;
    let mut direct_ok = true;
    let log_bandwidth = bandwidth.ln();
    let mut count = 0usize;
    for diag in diagonals {
        count += 1;
        if !diag.is_finite() || diag <= 0.0 {
            return None;
        }
        log_det += diag.ln() + log_bandwidth;
        if direct_ok {
            let scaled = diag * bandwidth;
            if !scaled.is_finite() || scaled == 0.0 {
                direct_ok = false;
            } else {
                det_l *= scaled;
                if !det_l.is_finite() || det_l == 0.0 {
                    direct_ok = false;
                }
            }
        }
    }
    if count != dim {
        return None;
    }
    let factor = if direct_ok {
        (2.0 * std::f64::consts::PI).powf(dim as f64 / 2.0) * det_l
    } else {
        ((dim as f64 / 2.0) * (2.0 * std::f64::consts::PI).ln() + log_det).exp()
    };
    if factor.is_nan() || factor < 0.0 {
        None
    } else {
        Some(factor)
    }
}

/// Density normalization factor for an unscaled covariance Cholesky factor
/// `L` (row stride `stride`, dimension `dim`).
fn gaussian_normalization_from_unscaled_cholesky(
    l: &[f64],
    stride: usize,
    dim: usize,
    bandwidth: f64,
) -> Option<f64> {
    gaussian_normalization_from_diagonals((0..dim).map(|i| l[i * stride + i]), dim, bandwidth)
}

/// Minimum number of query points before the CPU density loops are split across
/// rayon workers (feature `parallel`). Below it the whole call is µs-scale and
/// pool overhead would dominate. The chunked path is only taken when more than
/// one thread is available, so a single-thread run (e.g. the benchmark tracks,
/// which pin `RAYON_NUM_THREADS=1`) executes the exact same inline loop as a
/// build without the feature.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const PARALLEL_DENSITY_MIN_QUERIES: usize = crate::estimators::parallel::PARALLEL_MIN_QUERIES;

/// Minimum estimated Gaussian full-sum work
/// (`queries * candidates * (effective_dimensions + exp_cost)`) before
/// splitting queries across rayon workers. The extra `4` dimension-equivalents
/// account for the per-pair `exp` cost, which dominates low-dimensional
/// distance accumulation. Work-based gating lets small-P query-only
/// cross-entropy and high-K evaluations parallelize when the full sum is large
/// even below the box query-count threshold, while tiny calls stay sequential.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const PARALLEL_GAUSSIAN_MIN_WORK: usize = 1 << 19;

/// Per-candidate `exp` cost expressed in dimension-equivalents for the
/// Gaussian work estimate.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const GAUSSIAN_EXP_WORK_EQUIV: usize = 4;

/// Returns true when a Gaussian full-sum evaluation is large enough to amortize
/// rayon splitting and more than one worker is available.
#[cfg(feature = "parallel")]
fn gaussian_parallel_eligible(queries: usize, candidates: usize, dimensions: usize) -> bool {
    queries
        .saturating_mul(candidates)
        .saturating_mul(dimensions.max(1).saturating_add(GAUSSIAN_EXP_WORK_EQUIV))
        >= PARALLEL_GAUSSIAN_MIN_WORK
        && rayon::current_num_threads() > 1
}

/// Splits `n` queries into one chunk per rayon worker and evaluates `query` for
/// each index, reusing one scratch buffer per chunk.
///
/// Every query writes exactly one independent output, so the result is
/// bit-identical to the inline sequential loop. See
/// [`crate::estimators::parallel::chunked_map`] for the shared implementation.
#[cfg(feature = "parallel")]
fn parallel_chunked_queries<S, Init, F>(n: usize, init: Init, query: F) -> Array1<f64>
where
    S: Send,
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize) -> f64 + Sync + Send,
{
    Array1::from_vec(crate::estimators::parallel::chunked_map(n, init, query))
}

/// Kernel-based transfer entropy estimator.
///
/// $TE(X \to Y) = I(Y\_{\mathrm{future}}; X\_{\mathrm{past}} | Y\_{\mathrm{past}})$
///
/// # Const Generics
/// - `SRC_HIST`: Number of past source observations to include.
/// - `DEST_HIST`: Number of past destination observations to include.
/// - `STEP_SIZE`: Delay between observations.
/// - `D_SOURCE`: Dimensionality of source variable.
/// - `D_TARGET`: Dimensionality of destination variable.
/// - `D_JOINT`: $D_{\mathrm{target}} + (\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{source}}) + (\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{target}})$
/// - `D_XP_YP`: $(\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{source}}) + (\mathrm{DEST}\_\mathrm{HIST} \times D_{\mathrm{target}})$
/// - `D_YP`: $\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{target}}$
/// - `D_YF_YP`: $D_{\mathrm{target}} + (\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{target}})$
///
/// Kernel-based transfer entropy estimator.
///
/// ## Theory
///
#[doc = doc_snippets!(te_formula "Kernel-based", "", "")]
///
/// # Note on Dimensions
/// These dimensions must satisfy the mathematical relations defined by the slicing logic.
/// It is recommended to use the `new_kernel_te!` macro to instantiate this struct,
/// as it handles the dimension calculations automatically.
pub struct KernelTransferEntropy<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> {
    pub kernel_type: String,
    pub bandwidth: f64,
    pub source: Array2<f64>,
    pub dest: Array2<f64>,
    pub force_cpu: bool,
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
>
    KernelTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
    /// Creates a new `KernelTransferEntropy` estimator.
    ///
    /// # Arguments
    /// * `source`: Source time series.
    /// * `dest`: Destination time series.
    /// * `_src_hist_len`: Source history length (unused, rely on const generic).
    /// * `_dest_hist_len`: Destination history length (unused, rely on const generic).
    /// * `_step_size`: Step size (unused, rely on const generic).
    /// * `kernel_type`: "box" or "gaussian".
    /// * `bandwidth`: Kernel bandwidth.
    pub fn new(
        source: &Array2<f64>,
        dest: &Array2<f64>,
        _src_hist_len: usize,
        _dest_hist_len: usize,
        _step_size: usize,
        kernel_type: String,
        bandwidth: f64,
    ) -> Self {
        Self {
            kernel_type,
            bandwidth,
            source: source.clone(),
            dest: dest.clone(),
            force_cpu: false,
        }
    }

    /// Sets whether to force CPU implementation even if GPU support is available.
    pub fn set_force_cpu(&mut self, force_cpu: bool) {
        self.force_cpu = force_cpu;
    }

    /// Builds a single-space estimator, honouring `force_cpu`.
    fn new_est<const D: usize>(&self, data: Array2<f64>) -> KernelEntropy<D> {
        let mut est = KernelEntropy::<D>::new_with_kernel_type(
            data,
            self.kernel_type.clone(),
            self.bandwidth,
        );
        est.set_force_cpu(self.force_cpu);
        est
    }

    fn validate_inputs(&self) -> Option<usize> {
        validate_frames(&[(&self.source, D_SOURCE), (&self.dest, D_TARGET)])
    }

    fn observations_from(
        source: &Array2<f64>,
        dest: &Array2<f64>,
    ) -> Option<(Array2<f64>, Array2<f64>, Array2<f64>)> {
        validate_frames(&[(source, D_SOURCE), (dest, D_TARGET)])?;
        let (yf, yp, xp) = te_observations_const::<
            f64,
            SRC_HIST,
            DEST_HIST,
            STEP_SIZE,
            D_SOURCE,
            D_TARGET,
            D_JOINT,
            D_XP_YP,
            D_YP,
            D_YF_YP,
        >(source, dest, false);
        let rows = yf.nrows();
        if rows == 0
            || yp.nrows() != rows
            || xp.nrows() != rows
            || yf.ncols() != D_TARGET
            || yp.ncols() != DEST_HIST * D_TARGET
            || xp.ncols() != SRC_HIST * D_SOURCE
        {
            return None;
        }
        Some((yf, yp, xp))
    }

    /// A reusable draw function that caches the reorder-invariant marginal
    /// densities `p(Ypast)` and `p(Yfuture, Ypast)` and recomputes the joint and
    /// `p(Xpast, Ypast)` for each reshuffled source.
    pub(crate) fn prepared_draw(
        &self,
        method: crate::estimators::stats::TestMethod,
    ) -> Option<crate::estimators::stats::PreparedDraw<'_>> {
        self.validate_inputs()?;
        let (yf, yp, _xp) = Self::observations_from(&self.source, &self.dest)?;
        let n = yf.nrows();
        let mut yp_est = self.new_est::<D_YP>(yp.clone());
        yp_est.set_force_cpu(self.force_cpu);
        let p_yp = yp_est.kde_probability_density();
        if densities_invalid(&[&p_yp], n) {
            return None;
        }
        let yf_yp_views = [yp.view(), yf.view()];
        let yf_yp = concatenate_columns(&yf_yp_views)?;
        let mut yf_yp_est = self.new_est::<D_YF_YP>(yf_yp);
        yf_yp_est.set_force_cpu(self.force_cpu);
        let p_yf_yp = yf_yp_est.kde_probability_density();
        if densities_invalid(&[&p_yf_yp], n) {
            return None;
        }

        let kernel_type = self.kernel_type.clone();
        let bandwidth = self.bandwidth;
        let force_cpu = self.force_cpu;
        let source = self.source.clone();
        let dest = self.dest.clone();
        Some(Box::new(move |_i, rng| {
            let source0 = crate::estimators::stats::resample_rows(&source, method, rng);
            let validate = validate_frames(&[(&source0, D_SOURCE), (&dest, D_TARGET)]);
            if validate.is_none() {
                return f64::NAN;
            }
            let (yf, yp, xp) = te_observations_const::<
                f64,
                SRC_HIST,
                DEST_HIST,
                STEP_SIZE,
                D_SOURCE,
                D_TARGET,
                D_JOINT,
                D_XP_YP,
                D_YP,
                D_YF_YP,
            >(&source0, &dest, false);
            let rows = yf.nrows();
            if rows == 0
                || yp.nrows() != rows
                || xp.nrows() != rows
                || yf.ncols() != D_TARGET
                || yp.ncols() != DEST_HIST * D_TARGET
                || xp.ncols() != SRC_HIST * D_SOURCE
            {
                return f64::NAN;
            }
            let joint_views = [xp.view(), yp.view(), yf.view()];
            let joint_all = match concatenate_columns(&joint_views) {
                Some(data) => data,
                None => return f64::NAN,
            };
            let xp_yp_views = [xp.view(), yp.view()];
            let xp_yp = match concatenate_columns(&xp_yp_views) {
                Some(data) => data,
                None => return f64::NAN,
            };

            let mut joint_est = KernelEntropy::<D_JOINT>::new_with_kernel_type(
                joint_all,
                kernel_type.clone(),
                bandwidth,
            );
            joint_est.set_force_cpu(force_cpu);
            let p_joint_all = joint_est.kde_probability_density();

            let mut xp_yp_est = KernelEntropy::<D_XP_YP>::new_with_kernel_type(
                xp_yp,
                kernel_type.clone(),
                bandwidth,
            );
            xp_yp_est.set_force_cpu(force_cpu);
            let p_xp_yp = xp_yp_est.kde_probability_density();

            let n = p_joint_all.len();
            if densities_invalid(&[&p_joint_all, &p_xp_yp], n)
                || p_yp.len() != n
                || p_yf_yp.len() != n
            {
                return f64::NAN;
            }
            let mut acc = 0.0;
            for i in 0..n {
                let num = p_joint_all[i] * p_yp[i];
                let den = p_xp_yp[i] * p_yf_yp[i];
                if num > 0.0 && den > 0.0 {
                    acc += (num / den).ln();
                }
            }
            acc / n as f64
        }))
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> GlobalValue
    for KernelTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
    fn global_value(&self) -> f64 {
        mean_or_nan(&self.local_values())
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> OptionalLocalValues
    for KernelTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
    fn supports_local(&self) -> bool {
        true
    }

    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        Ok(self.local_values())
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> TransferEntropyEstimator
    for KernelTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_JOINT: usize,
    const D_XP_YP: usize,
    const D_YP: usize,
    const D_YF_YP: usize,
> LocalValues
    for KernelTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_JOINT,
        D_XP_YP,
        D_YP,
        D_YF_YP,
    >
{
    /// Computes local transfer entropy values.
    fn local_values(&self) -> Array1<f64> {
        let n_hint = self.source.nrows();
        if self.validate_inputs().is_none() {
            return nan_vector(n_hint);
        }
        let (yf, yp, xp) = match Self::observations_from(&self.source, &self.dest) {
            Some(parts) => parts,
            None => return nan_vector(n_hint),
        };
        let n = yf.nrows();
        let joint_views = [xp.view(), yp.view(), yf.view()];
        let xp_yp_views = [xp.view(), yp.view()];
        let yf_yp_views = [yp.view(), yf.view()];
        let joint_all = match concatenate_columns(&joint_views) {
            Some(data) => data,
            None => return nan_vector(n),
        };
        let xp_yp = match concatenate_columns(&xp_yp_views) {
            Some(data) => data,
            None => return nan_vector(n),
        };
        let yf_yp = match concatenate_columns(&yf_yp_views) {
            Some(data) => data,
            None => return nan_vector(n),
        };

        let mut joint_est = self.new_est::<D_JOINT>(joint_all);
        joint_est.set_force_cpu(self.force_cpu);
        let mut yp_est = self.new_est::<D_YP>(yp);
        yp_est.set_force_cpu(self.force_cpu);
        let mut xp_yp_est = self.new_est::<D_XP_YP>(xp_yp);
        xp_yp_est.set_force_cpu(self.force_cpu);
        let mut yf_yp_est = self.new_est::<D_YF_YP>(yf_yp);
        yf_yp_est.set_force_cpu(self.force_cpu);
        let sources: Vec<Box<dyn DensityJobSource>> = vec![
            Box::new(joint_est),
            Box::new(yp_est),
            Box::new(xp_yp_est),
            Box::new(yf_yp_est),
        ];
        let densities = batched_or_individual(&sources);
        if densities.iter().any(|d| density_invalid(d, n)) {
            return nan_vector(n);
        }
        let p_joint_all = &densities[0];
        let p_yp = &densities[1];
        let p_xp_yp = &densities[2];
        let p_yf_yp = &densities[3];

        let mut local_te = Array1::zeros(n);
        for i in 0..n {
            let num = p_joint_all[i] * p_yp[i];
            let den = p_xp_yp[i] * p_yf_yp[i];
            if num > 0.0 && den > 0.0 {
                local_te[i] = (num / den).ln();
            }
        }
        local_te
    }
}

/// Kernel-based conditional transfer entropy estimator.
///
/// $CTE(X \to Y | Z) = I(Y\_{\\mathrm{future}}; X\_{\\mathrm{past}} | Y\_{\\mathrm{past}}, Z\_{\\mathrm{past}})$
///
/// # Const Generics
/// - `SRC_HIST`, `DEST_HIST`, `COND_HIST`: History lengths.
/// - `STEP_SIZE`: Delay between observations.
/// - `D_SOURCE`, `D_TARGET`, `D_COND`: Input dimensionality.
/// - `D_JOINT`: $D_{\mathrm{target}} + (\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{source}}) + (\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{target}}) + (\mathrm{COND}\_\mathrm{HIST} \times D_{\\mathrm{cond}})$
/// - `D_XP_YP_ZP`: $(\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{source}}) + (\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{target}}) + (\mathrm{COND}\_\mathrm{HIST} \times D_{\\mathrm{cond}})$
/// - `D_YP_ZP`: $(\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{target}}) + (\mathrm{COND}\_\mathrm{HIST} \times D_{\\mathrm{cond}})$
/// - `D_YF_YP_ZP`: $D_{\mathrm{target}} + (\mathrm{SRC}\_\mathrm{HIST} \times D_{\mathrm{target}}) + (\mathrm{COND}\_\mathrm{HIST} \times D_{\\mathrm{cond}})$
///
/// Kernel-based conditional transfer entropy estimator.
///
/// ## Theory
///
#[doc = doc_snippets!(cte_formula "Kernel-based", "", "")]
///
/// # Note on Dimensions
/// These dimensions must satisfy the mathematical relations defined by the slicing logic.
/// It is recommended to use the `new_kernel_cte!` macro to instantiate this struct,
/// as it handles the dimension calculations automatically.
pub struct KernelConditionalTransferEntropy<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> {
    pub kernel_type: String,
    pub bandwidth: f64,
    pub source: Array2<f64>,
    pub dest: Array2<f64>,
    pub cond: Array2<f64>,
    pub force_cpu: bool,
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
>
    KernelConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
    /// Creates a new `KernelConditionalTransferEntropy` estimator.
    ///
    /// # Arguments
    /// * `source`: Source time series.
    /// * `dest`: Destination time series.
    /// * `cond`: Conditioning time series.
    /// * `_src_hist_len`, `_dest_hist_len`, `_cond_hist_len`, `_step_size`: (Unused, rely on const generics).
    /// * `kernel_type`: "box" or "gaussian".
    /// * `bandwidth`: Kernel bandwidth.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source: &Array2<f64>,
        dest: &Array2<f64>,
        cond: &Array2<f64>,
        _src_hist_len: usize,
        _dest_hist_len: usize,
        _cond_hist_len: usize,
        _step_size: usize,
        kernel_type: String,
        bandwidth: f64,
    ) -> Self {
        Self {
            kernel_type,
            bandwidth,
            source: source.clone(),
            dest: dest.clone(),
            cond: cond.clone(),
            force_cpu: false,
        }
    }

    /// Sets whether to force CPU implementation even if GPU support is available.
    pub fn set_force_cpu(&mut self, force_cpu: bool) {
        self.force_cpu = force_cpu;
    }

    /// Builds a single-space estimator, honouring `force_cpu`.
    fn new_est<const D: usize>(&self, data: Array2<f64>) -> KernelEntropy<D> {
        let mut est = KernelEntropy::<D>::new_with_kernel_type(
            data,
            self.kernel_type.clone(),
            self.bandwidth,
        );
        est.set_force_cpu(self.force_cpu);
        est
    }

    fn validate_inputs(&self) -> Option<usize> {
        validate_frames(&[
            (&self.source, D_SOURCE),
            (&self.dest, D_TARGET),
            (&self.cond, D_COND),
        ])
    }

    fn observations_from(
        source: &Array2<f64>,
        dest: &Array2<f64>,
        cond: &Array2<f64>,
    ) -> Option<CteObservations> {
        validate_frames(&[(source, D_SOURCE), (dest, D_TARGET), (cond, D_COND)])?;
        let (yf, yp, xp, zp) = cte_observations_const::<
            f64,
            SRC_HIST,
            DEST_HIST,
            COND_HIST,
            STEP_SIZE,
            D_SOURCE,
            D_TARGET,
            D_COND,
            D_JOINT,
            D_XP_YP_ZP,
            D_YP_ZP,
            D_YF_YP_ZP,
        >(source, dest, cond, false);
        let rows = yf.nrows();
        if rows == 0
            || yp.nrows() != rows
            || xp.nrows() != rows
            || zp.nrows() != rows
            || yf.ncols() != D_TARGET
            || yp.ncols() != DEST_HIST * D_TARGET
            || xp.ncols() != SRC_HIST * D_SOURCE
            || zp.ncols() != COND_HIST * D_COND
        {
            return None;
        }
        Some((yf, yp, xp, zp))
    }

    /// A reusable draw function that caches the reorder-invariant marginal
    /// densities `p(Ypast, Zpast)` and `p(Yfuture, Ypast, Zpast)` and recomputes
    /// the joint and `p(Xpast, Ypast, Zpast)` for each reshuffled source.
    pub(crate) fn prepared_draw(
        &self,
        method: crate::estimators::stats::TestMethod,
    ) -> Option<crate::estimators::stats::PreparedDraw<'_>> {
        self.validate_inputs()?;
        let (yf, yp, _xp, zp) = Self::observations_from(&self.source, &self.dest, &self.cond)?;
        let n = yf.nrows();
        let yp_zp_views = [yp.view(), zp.view()];
        let yp_zp = concatenate_columns(&yp_zp_views)?;
        let mut yp_zp_est = self.new_est::<D_YP_ZP>(yp_zp);
        yp_zp_est.set_force_cpu(self.force_cpu);
        let p_yp_zp = yp_zp_est.kde_probability_density();
        if densities_invalid(&[&p_yp_zp], n) {
            return None;
        }
        let yf_yp_zp_views = [yp.view(), yf.view(), zp.view()];
        let yf_yp_zp = concatenate_columns(&yf_yp_zp_views)?;
        let mut yf_yp_zp_est = self.new_est::<D_YF_YP_ZP>(yf_yp_zp);
        yf_yp_zp_est.set_force_cpu(self.force_cpu);
        let p_yf_yp_zp = yf_yp_zp_est.kde_probability_density();
        if densities_invalid(&[&p_yf_yp_zp], n) {
            return None;
        }

        let kernel_type = self.kernel_type.clone();
        let bandwidth = self.bandwidth;
        let force_cpu = self.force_cpu;
        let source = self.source.clone();
        let dest = self.dest.clone();
        let cond = self.cond.clone();
        Some(Box::new(move |_i, rng| {
            let source0 = crate::estimators::stats::resample_rows(&source, method, rng);
            let validates =
                validate_frames(&[(&source0, D_SOURCE), (&dest, D_TARGET), (&cond, D_COND)]);
            if validates.is_none() {
                return f64::NAN;
            }
            let (yf, yp, xp, zp) = cte_observations_const::<
                f64,
                SRC_HIST,
                DEST_HIST,
                COND_HIST,
                STEP_SIZE,
                D_SOURCE,
                D_TARGET,
                D_COND,
                D_JOINT,
                D_XP_YP_ZP,
                D_YP_ZP,
                D_YF_YP_ZP,
            >(&source0, &dest, &cond, false);
            let rows = yf.nrows();
            if rows == 0
                || yp.nrows() != rows
                || xp.nrows() != rows
                || zp.nrows() != rows
                || yf.ncols() != D_TARGET
                || yp.ncols() != DEST_HIST * D_TARGET
                || xp.ncols() != SRC_HIST * D_SOURCE
                || zp.ncols() != COND_HIST * D_COND
            {
                return f64::NAN;
            }
            let joint_views = [xp.view(), yp.view(), yf.view(), zp.view()];
            let joint_all = match concatenate_columns(&joint_views) {
                Some(data) => data,
                None => return f64::NAN,
            };
            let xp_yp_zp_views = [xp.view(), yp.view(), zp.view()];
            let xp_yp_zp = match concatenate_columns(&xp_yp_zp_views) {
                Some(data) => data,
                None => return f64::NAN,
            };

            let mut joint_est = KernelEntropy::<D_JOINT>::new_with_kernel_type(
                joint_all,
                kernel_type.clone(),
                bandwidth,
            );
            joint_est.set_force_cpu(force_cpu);
            let p_joint_all = joint_est.kde_probability_density();

            let mut xp_yp_zp_est = KernelEntropy::<D_XP_YP_ZP>::new_with_kernel_type(
                xp_yp_zp,
                kernel_type.clone(),
                bandwidth,
            );
            xp_yp_zp_est.set_force_cpu(force_cpu);
            let p_xp_yp_zp = xp_yp_zp_est.kde_probability_density();

            let n = p_joint_all.len();
            if densities_invalid(&[&p_joint_all, &p_xp_yp_zp], n)
                || p_yp_zp.len() != n
                || p_yf_yp_zp.len() != n
            {
                return f64::NAN;
            }
            let mut acc = 0.0;
            for i in 0..n {
                let num = p_joint_all[i] * p_yp_zp[i];
                let den = p_xp_yp_zp[i] * p_yf_yp_zp[i];
                if num > 0.0 && den > 0.0 {
                    acc += (num / den).ln();
                }
            }
            acc / n as f64
        }))
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> GlobalValue
    for KernelConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
    fn global_value(&self) -> f64 {
        mean_or_nan(&self.local_values())
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> OptionalLocalValues
    for KernelConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
    fn supports_local(&self) -> bool {
        true
    }

    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        Ok(self.local_values())
    }
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> ConditionalTransferEntropyEstimator
    for KernelConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
}

impl<
    const SRC_HIST: usize,
    const DEST_HIST: usize,
    const COND_HIST: usize,
    const STEP_SIZE: usize,
    const D_SOURCE: usize,
    const D_TARGET: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D_XP_YP_ZP: usize,
    const D_YP_ZP: usize,
    const D_YF_YP_ZP: usize,
> LocalValues
    for KernelConditionalTransferEntropy<
        SRC_HIST,
        DEST_HIST,
        COND_HIST,
        STEP_SIZE,
        D_SOURCE,
        D_TARGET,
        D_COND,
        D_JOINT,
        D_XP_YP_ZP,
        D_YP_ZP,
        D_YF_YP_ZP,
    >
{
    /// Computes local conditional transfer entropy values.
    fn local_values(&self) -> Array1<f64> {
        let n_hint = self.source.nrows();
        if self.validate_inputs().is_none() {
            return nan_vector(n_hint);
        }
        let (yf, yp, xp, zp) = match Self::observations_from(&self.source, &self.dest, &self.cond) {
            Some(parts) => parts,
            None => return nan_vector(n_hint),
        };
        let n = yf.nrows();
        let joint_views = [xp.view(), yp.view(), yf.view(), zp.view()];
        let xp_yp_zp_views = [xp.view(), yp.view(), zp.view()];
        let yp_zp_views = [yp.view(), zp.view()];
        let yf_yp_zp_views = [yp.view(), yf.view(), zp.view()];
        let joint_all = match concatenate_columns(&joint_views) {
            Some(data) => data,
            None => return nan_vector(n),
        };
        let xp_yp_zp = match concatenate_columns(&xp_yp_zp_views) {
            Some(data) => data,
            None => return nan_vector(n),
        };
        let yp_zp = match concatenate_columns(&yp_zp_views) {
            Some(data) => data,
            None => return nan_vector(n),
        };
        let yf_yp_zp = match concatenate_columns(&yf_yp_zp_views) {
            Some(data) => data,
            None => return nan_vector(n),
        };

        let mut joint_est = self.new_est::<D_JOINT>(joint_all);
        joint_est.set_force_cpu(self.force_cpu);
        let mut xp_yp_zp_est = self.new_est::<D_XP_YP_ZP>(xp_yp_zp);
        xp_yp_zp_est.set_force_cpu(self.force_cpu);
        let mut yp_zp_est = self.new_est::<D_YP_ZP>(yp_zp);
        yp_zp_est.set_force_cpu(self.force_cpu);
        let mut yf_yp_zp_est = self.new_est::<D_YF_YP_ZP>(yf_yp_zp);
        yf_yp_zp_est.set_force_cpu(self.force_cpu);
        let sources: Vec<Box<dyn DensityJobSource>> = vec![
            Box::new(joint_est),
            Box::new(xp_yp_zp_est),
            Box::new(yp_zp_est),
            Box::new(yf_yp_zp_est),
        ];
        let densities = batched_or_individual(&sources);
        if densities.iter().any(|d| density_invalid(d, n)) {
            return nan_vector(n);
        }
        let p_joint_all = &densities[0];
        let p_xp_yp_zp = &densities[1];
        let p_yp_zp = &densities[2];
        let p_yf_yp_zp = &densities[3];

        let mut local_cte = Array1::zeros(n);
        for i in 0..n {
            let num = p_joint_all[i] * p_yp_zp[i];
            let den = p_xp_yp_zp[i] * p_yf_yp_zp[i];
            if num > 0.0 && den > 0.0 {
                local_cte[i] = (num / den).ln();
            }
        }
        local_cte
    }
}

/// Type-erases a single KDE space so multi-space estimators (MI/CMI/TE/CTE)
/// can dispatch every density evaluation through one batched GPU round-trip.
///
/// [`density`](Self::density) is the always-available path (GPU gates + CPU
/// fallback); [`try_job`](Self::try_job) exposes the packed GPU job when the
/// space is GPU-eligible.
pub(crate) trait DensityJobSource {
    fn density(&self) -> Array1<f64>;
    /// False for compatibility estimators carrying a deferred validation error
    /// or otherwise unusable state; GPU batching must never bypass the CPU NaN
    /// behavior for these.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    fn is_valid(&self) -> bool {
        true
    }
    #[cfg(feature = "gpu")]
    fn try_job(&self) -> Option<BatchJob>;
}

impl<const K: usize> DensityJobSource for KernelEntropy<K> {
    fn density(&self) -> Array1<f64> {
        self.kde_probability_density()
    }
    fn is_valid(&self) -> bool {
        self.validation_error.is_none() && self.n_samples > 0 && !self.points.is_empty()
    }
    #[cfg(feature = "gpu")]
    fn try_job(&self) -> Option<BatchJob> {
        self.try_density_job()
    }
}

/// Evaluates every space's density, batching all of them into a single GPU
/// round-trip when every space is GPU-eligible, otherwise falling back to
/// per-space evaluation.
fn batched_or_individual(sources: &[Box<dyn DensityJobSource>]) -> Vec<Array1<f64>> {
    #[cfg(feature = "gpu")]
    {
        if let Some(densities) = super::kernel_gpu::try_density_batch(sources) {
            return densities;
        }
    }
    sources.iter().map(|s| s.density()).collect()
}

macro_rules! impl_kernel_mi {
    ($name:ident, $num_rvs:expr, ($($d_param:ident),*), ($($d_idx:expr),*)) => {
        #[doc = concat!("Kernel-based mutual information estimator for ", stringify!($num_rvs), " random variables")]
        ///
        /// ## Theory
        ///
        #[doc = doc_snippets!(mi_formula "Kernel-based", "", "")]
        pub struct $name<const D_JOINT: usize, $(const $d_param: usize),*> {
            pub kernel_type: String,
            pub bandwidth: f64,
            pub data: Vec<Array2<f64>>,
            pub force_cpu: bool,
        }

        impl<const D_JOINT: usize, $(const $d_param: usize),*> $name<D_JOINT, $($d_param),*> {
            pub fn new(series: &[Array2<f64>], kernel_type: String, bandwidth: f64) -> Self {
                Self {
                    kernel_type,
                    bandwidth,
                    data: series.to_vec(),
                    force_cpu: false,
                }
            }

            /// Sets whether to force CPU implementation even if GPU support is available
            pub fn set_force_cpu(&mut self, force_cpu: bool) {
                self.force_cpu = force_cpu;
            }

            /// Builds a single-space estimator, honouring `force_cpu`.
            fn new_est<const D: usize>(&self, data: Array2<f64>) -> KernelEntropy<D> {
                let mut est = KernelEntropy::<D>::new_with_kernel_type(
                    data,
                    self.kernel_type.clone(),
                    self.bandwidth,
                );
                est.set_force_cpu(self.force_cpu);
                est
            }

            fn validate_series(&self) -> Option<usize> {
                if self.data.len() != $num_rvs {
                    return None;
                }
                let n = self.data.first()?.nrows();
                if n == 0
                    || self
                        .data
                        .iter()
                        .any(|d| d.nrows() != n || d.ncols() == 0)
                {
                    return None;
                }
                Some(n)
            }

            /// A reusable draw function that caches the reorder-invariant
            /// marginal densities and recomputes only the joint density per draw.
            pub(crate) fn prepared_draw(
                &self,
                method: crate::estimators::stats::TestMethod,
            ) -> Option<crate::estimators::stats::PreparedDraw<'_>> {
                let n = self.validate_series()?;
                let mut sum_log_marginals = Array1::<f64>::zeros(n);
                $(
                    let marginal_density =
                        self.new_est::<$d_param>(self.data[$d_idx].clone())
                            .kde_probability_density();
                    if densities_invalid(&[&marginal_density], n) {
                        return None;
                    }
                    for (acc, p) in sum_log_marginals.iter_mut().zip(marginal_density.iter()) {
                        if *p > 0.0 {
                            *acc += p.ln();
                        }
                    }
                )*
                let kernel_type = self.kernel_type.clone();
                let bandwidth = self.bandwidth;
                let force_cpu = self.force_cpu;
                let data = self.data.clone();
                Some(Box::new(move |_i, rng| {
                    let mut permuted = data.clone();
                    permuted[0] =
                        crate::estimators::stats::resample_rows(&permuted[0], method, rng);
                    let joint_views: Vec<_> = permuted.iter().map(|d| d.view()).collect();
                    let joint_data = match concatenate_columns(&joint_views) {
                        Some(data) => data,
                        None => return f64::NAN,
                    };
                    let mut est = KernelEntropy::<D_JOINT>::new_with_kernel_type(
                        joint_data,
                        kernel_type.clone(),
                        bandwidth,
                    );
                    est.set_force_cpu(force_cpu);
                    let joint = est.kde_probability_density();
                    let n = sum_log_marginals.len();
                    if densities_invalid(&[&joint], n) {
                        return f64::NAN;
                    }
                    let mut acc = 0.0;
                    for i in 0..n {
                        if joint[i] > 0.0 {
                            acc += joint[i].ln() - sum_log_marginals[i];
                        }
                    }
                    acc / n as f64
                }))
            }
        }

        impl<const D_JOINT: usize, $(const $d_param: usize),*> GlobalValue for $name<D_JOINT, $($d_param),*> {
            fn global_value(&self) -> f64 {
                mean_or_nan(&self.local_values())
            }
        }

        impl<const D_JOINT: usize, $(const $d_param: usize),*> OptionalLocalValues for $name<D_JOINT, $($d_param),*> {
            fn supports_local(&self) -> bool { true }
            fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
                Ok(self.local_values())
            }
        }

        impl<const D_JOINT: usize, $(const $d_param: usize),*> MutualInformationEstimator for $name<D_JOINT, $($d_param),*> {}

        impl<const D_JOINT: usize, $(const $d_param: usize),*> LocalValues for $name<D_JOINT, $($d_param),*> {
            fn local_values(&self) -> Array1<f64> {
                let n_hint = self.data.first().map(|d| d.nrows()).unwrap_or(0);
                let n = match self.validate_series() {
                    Some(n) => n,
                    None => return nan_vector(n_hint),
                };
                let joint_views: Vec<_> = self.data.iter().map(|d| d.view()).collect();
                let joint_data = match concatenate_columns(&joint_views) {
                    Some(data) => data,
                    None => return nan_vector(n),
                };

                let sources: Vec<Box<dyn DensityJobSource>> = vec![
                    Box::new(self.new_est::<D_JOINT>(joint_data)),
                    $(Box::new(self.new_est::<$d_param>(self.data[$d_idx].clone()))
                        as Box<dyn DensityJobSource>),*
                ];

                let densities = batched_or_individual(&sources);
                if densities.iter().any(|d| density_invalid(d, n)) {
                    return nan_vector(n);
                }
                let joint_density = &densities[0];
                let marginal_densities = &densities[1..];

                let mut local_mi = Array1::zeros(n);
                for i in 0..n {
                    let mut sum_log_p_marginals = 0.0;
                    for densities in marginal_densities {
                        if densities[i] > 0.0 {
                            sum_log_p_marginals += densities[i].ln();
                        }
                    }
                    if joint_density[i] > 0.0 {
                        local_mi[i] = joint_density[i].ln() - sum_log_p_marginals;
                    }
                }
                local_mi
            }
        }
    };
}

impl_kernel_mi!(KernelMutualInformation2, 2, (D1, D2), (0, 1));
impl_kernel_mi!(KernelMutualInformation3, 3, (D1, D2, D3), (0, 1, 2));
impl_kernel_mi!(KernelMutualInformation4, 4, (D1, D2, D3, D4), (0, 1, 2, 3));
impl_kernel_mi!(
    KernelMutualInformation5,
    5,
    (D1, D2, D3, D4, D5),
    (0, 1, 2, 3, 4)
);
impl_kernel_mi!(
    KernelMutualInformation6,
    6,
    (D1, D2, D3, D4, D5, D6),
    (0, 1, 2, 3, 4, 5)
);

/// Kernel-based conditional mutual information estimator for continuous data
///
/// ## Theory
///
#[doc = doc_snippets!(cmi_formula "Kernel-based", "", "")]
///
/// # Const Generics
/// - `D1`, `D2`, `D_COND`: Dimensions of input variables.
/// - `D_JOINT`: $D_1 + D_2 + D_{\mathrm{cond}}$
/// - `D1_COND`: $D_1 + D_{\mathrm{cond}}$
/// - `D2_COND`: $D_2 + D_{\mathrm{cond}}$
pub struct KernelConditionalMutualInformation<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> {
    pub kernel_type: String,
    pub bandwidth: f64,
    pub series: Vec<Array2<f64>>,
    pub cond: Array2<f64>,
    pub force_cpu: bool,
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> KernelConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
    /// Create a new KernelConditionalMutualInformation estimator.
    pub fn new(
        series: &[Array2<f64>],
        cond: &Array2<f64>,
        _kernel_type: String,
        _bandwidth: f64,
    ) -> Self {
        Self {
            kernel_type: _kernel_type,
            bandwidth: _bandwidth,
            series: series.to_vec(),
            cond: cond.clone(),
            force_cpu: false,
        }
    }

    /// Sets whether to force CPU implementation even if GPU support is available.
    pub fn set_force_cpu(&mut self, force_cpu: bool) {
        self.force_cpu = force_cpu;
    }

    /// Builds a single-space estimator, honouring `force_cpu`.
    fn new_est<const D: usize>(&self, data: Array2<f64>) -> KernelEntropy<D> {
        let mut est = KernelEntropy::<D>::new_with_kernel_type(
            data,
            self.kernel_type.clone(),
            self.bandwidth,
        );
        est.set_force_cpu(self.force_cpu);
        est
    }

    fn validate_inputs(&self) -> Option<usize> {
        if self.series.len() != 2 {
            return None;
        }
        let first = self.series.first()?;
        let second = self.series.get(1)?;
        let n = first.nrows();
        if n == 0
            || self.cond.nrows() != n
            || self.cond.ncols() == 0
            || first.ncols() == 0
            || second.ncols() == 0
        {
            return None;
        }
        Some(n)
    }

    /// A reusable draw function that caches the reorder-invariant marginal
    /// densities `p(Z)` and `p(Y, Z)` and recomputes only the joint and `p(X, Z)`.
    pub(crate) fn prepared_draw(
        &self,
        method: crate::estimators::stats::TestMethod,
    ) -> Option<crate::estimators::stats::PreparedDraw<'_>> {
        let n = self.validate_inputs()?;
        let p_cond = self
            .new_est::<D_COND>(self.cond.clone())
            .kde_probability_density();

        let xi_z2_views = [self.series[1].view(), self.cond.view()];
        let xi_z2 = concatenate_columns(&xi_z2_views)?;
        let p_marg2 = self.new_est::<D2_COND>(xi_z2).kde_probability_density();
        if densities_invalid(&[&p_cond, &p_marg2], n) {
            return None;
        }

        let kernel_type = self.kernel_type.clone();
        let bandwidth = self.bandwidth;
        let force_cpu = self.force_cpu;
        let series0 = self.series[0].clone();
        let series1 = self.series[1].clone();
        let cond = self.cond.clone();
        Some(Box::new(move |_i, rng| {
            let x0 = crate::estimators::stats::resample_rows(&series0, method, rng);
            let all_views = [x0.view(), series1.view(), cond.view()];
            let all_data = match concatenate_columns(&all_views) {
                Some(data) => data,
                None => return f64::NAN,
            };
            let mut joint = KernelEntropy::<D_JOINT>::new_with_kernel_type(
                all_data,
                kernel_type.clone(),
                bandwidth,
            );
            joint.set_force_cpu(force_cpu);
            let p_joint_all = joint.kde_probability_density();

            let xi_z1_views = [x0.view(), cond.view()];
            let xi_z1 = match concatenate_columns(&xi_z1_views) {
                Some(data) => data,
                None => return f64::NAN,
            };
            let mut marg1 = KernelEntropy::<D1_COND>::new_with_kernel_type(
                xi_z1,
                kernel_type.clone(),
                bandwidth,
            );
            marg1.set_force_cpu(force_cpu);
            let p_marg1 = marg1.kde_probability_density();

            let n = p_joint_all.len();
            if densities_invalid(&[&p_joint_all, &p_marg1], n)
                || p_cond.len() != n
                || p_marg2.len() != n
            {
                return f64::NAN;
            }
            let mut acc = 0.0;
            for i in 0..n {
                let num = p_joint_all[i] * p_cond[i];
                let den = p_marg1[i] * p_marg2[i];
                if p_joint_all[i] > 0.0 && p_cond[i] > 0.0 && den > 0.0 {
                    acc += (num / den).ln();
                }
            }
            acc / n as f64
        }))
    }
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> GlobalValue for KernelConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
    fn global_value(&self) -> f64 {
        mean_or_nan(&self.local_values())
    }
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> OptionalLocalValues
    for KernelConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
    fn supports_local(&self) -> bool {
        true
    }

    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        Ok(self.local_values())
    }
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> ConditionalMutualInformationEstimator
    for KernelConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
}

impl<
    const D1: usize,
    const D2: usize,
    const D_COND: usize,
    const D_JOINT: usize,
    const D1_COND: usize,
    const D2_COND: usize,
> LocalValues for KernelConditionalMutualInformation<D1, D2, D_COND, D_JOINT, D1_COND, D2_COND>
{
    fn local_values(&self) -> Array1<f64> {
        let n_hint = self
            .series
            .first()
            .map(|d| d.nrows())
            .unwrap_or(self.cond.nrows());
        let n = match self.validate_inputs() {
            Some(n) => n,
            None => return nan_vector(n_hint),
        };
        let mut all_data_vec = self.series.iter().map(|d| d.view()).collect::<Vec<_>>();
        all_data_vec.push(self.cond.view());
        let all_data = match concatenate_columns(&all_data_vec) {
            Some(data) => data,
            None => return nan_vector(n),
        };

        let xi_z1_views = [self.series[0].view(), self.cond.view()];
        let xi_z2_views = [self.series[1].view(), self.cond.view()];
        let xi_z1 = match concatenate_columns(&xi_z1_views) {
            Some(data) => data,
            None => return nan_vector(n),
        };
        let xi_z2 = match concatenate_columns(&xi_z2_views) {
            Some(data) => data,
            None => return nan_vector(n),
        };

        let sources: Vec<Box<dyn DensityJobSource>> = vec![
            Box::new(self.new_est::<D_JOINT>(all_data)),
            Box::new(self.new_est::<D_COND>(self.cond.clone())),
            Box::new(self.new_est::<D1_COND>(xi_z1)),
            Box::new(self.new_est::<D2_COND>(xi_z2)),
        ];
        let densities = batched_or_individual(&sources);
        if densities.iter().any(|d| density_invalid(d, n)) {
            return nan_vector(n);
        }
        let p_joint_all = &densities[0];
        let p_cond = &densities[1];
        let p_marg1 = &densities[2];
        let p_marg2 = &densities[3];

        let mut local_cmi = Array1::zeros(n);
        for i in 0..n {
            let num = p_joint_all[i] * p_cond[i];
            let den = p_marg1[i] * p_marg2[i];
            if p_joint_all[i] > 0.0 && p_cond[i] > 0.0 && den > 0.0 {
                local_cmi[i] = (num / den).ln();
            }
        }
        local_cmi
    }
}

/// Input data representation for kernel entropy estimation
///
/// This enum allows the kernel entropy estimator to accept both 1D and 2D data arrays,
/// providing flexibility in how data is passed to the estimator.
pub enum KernelData {
    /// One-dimensional data: `Array1<f64>` where each element is a data point
    OneDimensional(Array1<f64>),

    /// Two-dimensional data: `Array2<f64>` where rows are data points and columns are dimensions
    /// First dimension (rows) = samples, second dimension (columns) = features/dimensions
    TwoDimensional(Array2<f64>),
}

impl From<Array1<f64>> for KernelData {
    fn from(array: Array1<f64>) -> Self {
        KernelData::OneDimensional(array)
    }
}

impl From<Array2<f64>> for KernelData {
    fn from(array: Array2<f64>) -> Self {
        KernelData::TwoDimensional(array)
    }
}

/// Kernel-based entropy estimator for continuous data
///
/// This struct implements entropy estimation using kernel density estimation (KDE).
/// It supports both box (uniform) and Gaussian kernels, and can handle data of any dimensionality
/// (specified by the generic parameter K).
///
/// # Features
///
/// - Supports both box and Gaussian kernels
/// - Handles multi-dimensional data efficiently
/// - Uses a KD-tree for box-kernel neighbor counts and full whitened sums for Gaussian densities
/// - Implements proper bandwidth scaling for Gaussian kernels (CPU f64; GPU f32)
/// - Provides both global and local entropy values
/// - Supports GPU acceleration when compiled with the `gpu` feature flag
///
/// # Bandwidth Scaling
///
/// The two kernel types handle bandwidth differently:
///
/// - **Box Kernel**: Uses the raw bandwidth value without scaling. The bandwidth directly
///   determines the size of the hypercube within which points are counted.
///
/// - **Gaussian Kernel**: Scales the full covariance matrix of the data by the squared bandwidth,
///   matching the behavior of scipy.stats.gaussian_kde. This makes the estimator
///   adaptive to the scale and correlation of the data across all dimensions.
///
/// # GPU Acceleration
///
/// When compiled with the `gpu` feature flag, this implementation can use GPU
/// acceleration for both kernel types:
///
/// - **Gaussian Kernel**: GPU acceleration is automatically used for datasets with 1200 or more points
///   on integrated GPUs (1000 on discrete cards). Both CPU and GPU evaluate the full Gaussian
///   kernel sum (no radius truncation); GPU arithmetic is f32.
///
/// - **Box Kernel**: GPU acceleration is automatically used for datasets with 4000 or more points
///   on integrated GPUs (1000 on discrete cards).
///   For smaller datasets, the CPU implementation is used as it's faster due to the overhead of GPU setup.
///
/// These are built-in defaults, tunable per machine with `INFOMEASURE_GPU_MIN_GAUSSIAN`
/// and `INFOMEASURE_GPU_MIN_BOX`.
///
/// # Examples
///
/// ```
/// use infomeasure::estimators::entropy::Entropy;
/// use infomeasure::estimators::entropy::LocalValues;
/// use infomeasure::estimators::traits::GlobalValue;
/// use ndarray::Array1;
///
/// // Create some 1D data
/// let data = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
///
/// // Calculate entropy using box kernel
/// let box_entropy = Entropy::new_kernel(data.clone(), 0.5);
/// let box_global_value = box_entropy.global_value();
/// let box_local_values = box_entropy.local_values();
///
/// // Calculate entropy using Gaussian kernel
/// let gaussian_entropy = Entropy::new_kernel_with_type(data, "gaussian".to_string(), 0.5);
/// let gaussian_global_value = gaussian_entropy.global_value();
/// let gaussian_local_values = gaussian_entropy.local_values();
/// ```
pub struct KernelEntropy<const K: usize> {
    /// Data points stored in a format suitable for KD-tree operations
    pub points: Vec<[f64; K]>,
    /// Number of data points
    pub n_samples: usize,
    /// Type of kernel to use ("box" or "gaussian")
    pub kernel_type: String,
    /// Bandwidth parameter controlling the smoothness of the density estimate
    pub bandwidth: f64,
    /// KD-tree over the original `points` used by the exact inclusive box
    /// kernel and by legacy nearest-neighbor helper computations. Gaussian
    /// models store a one-point placeholder tree because their full-sum density
    /// path evaluates stored whitened points directly.
    pub tree: KdTreeKernel<K>,
    /// Standard deviations of the data in each dimension (used for Gaussian kernel scaling)
    pub std_devs: [f64; K],
    /// Lower triangular matrix L from Cholesky decomposition of the **unscaled**
    /// covariance matrix (Σ), stored flat row-major (length K*K) for cache-friendly
    /// Mahalanobis forward substitution. Bandwidth is applied separately by
    /// dividing centered points/differences by `bandwidth` before solving and in
    /// the normalization factor (`L_h = L * h`), avoiding `Σ * h^2` overflow.
    /// `None` for box kernels and rank-reduced Gaussian models (see [`Self::gaussian_transform`]).
    pub cholesky_factor: Option<Vec<f64>>,
    /// Largest eigenvector scale retained for the Gaussian covariance, kept for API
    /// compatibility; CPU density evaluation now sums all kernel contributions.
    pub max_eigenvalue: f64,
    /// Sample mean per dimension (used by the Gaussian whitening transform); `None` for box kernel
    pub mean: Option<[f64; K]>,
    /// Data points transformed by `y = L⁻¹((x - mean) / h)` where `L` is the
    /// stored **unscaled** Cholesky factor (or the corresponding rank-reduced
    /// transform `L_p⁻¹((proj(x) - mean_p) / h)` padded with zeros beyond the
    /// effective rank); `Some` only for the Gaussian kernel when a covariance
    /// factorization is available. In whitened space the Mahalanobis distance
    /// is a plain Euclidean distance.
    pub whitened_points: Option<Vec<[f64; K]>>,
    /// KD-tree built on `whitened_points`, retained for API compatibility.
    /// CPU and GPU density evaluation now use the full whitened point set
    /// directly, so this field is currently always `None`.
    pub whitened_tree: Option<KdTreeKernel<K>>,
    /// Rank-reduced Gaussian transform for data with covariance eigenvalues <= 1e-10.
    /// `None` for full-rank Gaussian models and box kernels.
    pub gaussian_transform: Option<GaussianTransform<K>>,
    /// Deferred validation error retained by the infallible compatibility
    /// constructors (`new`, `new_with_kernel_type`, ...). Fallible `try_*`
    /// constructors return the error directly instead.
    pub validation_error: Option<KernelError>,
    /// Force CPU implementation even if GPU support is available
    pub force_cpu: bool,
}
impl<const K: usize> CrossEntropy for KernelEntropy<K> {
    fn cross_entropy(&self, other: &KernelEntropy<K>) -> f64 {
        // H(P || Q) = -1/N_p * sum(ln q(x_i)), where self supplies the P
        // points and `other` models Q. Only Q needs covariance/rank metadata;
        // P may itself be rank-deficient (or have a deferred validation error)
        // without affecting a valid Q calculation.
        if self.points.is_empty() {
            return f64::NAN;
        }
        other
            .try_cross_entropy_at_points_slice(&self.points)
            .unwrap_or(f64::NAN)
    }
}

impl<const K: usize> JointEntropy for KernelEntropy<K> {
    type Source = Array1<f64>;
    type Params = (String, f64); // kernel_type, bandwidth

    fn joint_entropy(series: &[Self::Source], params: Self::Params) -> f64 {
        if series.len() != K {
            return f64::NAN;
        }
        if series.is_empty() {
            return 0.0;
        }

        let n_samples = series[0].len();
        if series.iter().any(|s| s.len() != n_samples) {
            return f64::NAN;
        }

        let mut data = Array2::zeros((n_samples, K));
        for (j, s) in series.iter().enumerate() {
            for i in 0..n_samples {
                data[[i, j]] = s[i];
            }
        }

        match KernelEntropy::<K>::try_new_with_kernel_type(
            KernelData::TwoDimensional(data),
            params.0,
            params.1,
        ) {
            Ok(estimator) => GlobalValue::global_value(&estimator),
            Err(_) => f64::NAN,
        }
    }
}
impl<const K: usize> KernelEntropy<K> {
    /// Internal constructor used by the runtime-dimensional API. It builds the
    /// const-K density engine directly from already validated, finite points
    /// without materialising an intermediate `Array2` matrix.
    #[cfg(feature = "kernel-runtime")]
    pub(crate) fn try_from_points_with_runtime_config(
        points: Vec<[f64; K]>,
        kernel_type: &str,
        bandwidth: f64,
        eigen_threshold: f64,
    ) -> Result<Self, KernelError> {
        let _ = validate_kernel_config(bandwidth, kernel_type)?;
        if !eigen_threshold.is_finite() || eigen_threshold < 0.0 {
            return Err(KernelError::InvalidEigenThreshold {
                threshold: eigen_threshold,
            });
        }
        if points.is_empty() {
            return Err(KernelError::EmptyData);
        }
        let (estimator, result) =
            Self::build_from_points_with_threshold(points, kernel_type, bandwidth, eigen_threshold);
        result.map(|()| estimator)
    }

    /// Creates a new KernelEntropy estimator with the default "box" kernel
    ///
    /// # Arguments
    ///
    /// * `data` - Input data for entropy estimation (1D or 2D)
    /// * `bandwidth` - Bandwidth parameter controlling the smoothness of the density estimate
    ///
    /// # Returns
    ///
    /// A new KernelEntropy instance configured with a box kernel
    ///
    /// Compatibility constructor: invalid input is retained as a deferred
    /// [`KernelError`] and evaluation returns NaN instead of panicking. Use
    /// [`Self::try_new`] for a structured `Result`.
    pub fn new(data: impl Into<KernelData>, bandwidth: f64) -> Self {
        Self::new_with_kernel_type(data, "box".to_string(), bandwidth)
    }

    /// Creates a fallible `KernelEntropy` estimator with a specified kernel type.
    ///
    /// Validates bandwidth, kernel name, data dimensionality, finiteness and
    /// Gaussian covariance rank without panicking.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelError`] for invalid bandwidth/kernel, empty or
    /// non-finite data, dimension mismatches, too few samples for a Gaussian
    /// estimate, or degenerate/rank-zero Gaussian covariance.
    pub fn try_new_with_kernel_type(
        data: impl Into<KernelData>,
        kernel_type: String,
        bandwidth: f64,
    ) -> Result<Self, KernelError> {
        let _ = validate_kernel_config(bandwidth, &kernel_type)?;
        let data = data.into();
        let (_, points) = Self::collect_points(&data);
        let points = points?;
        let (estimator, result) = Self::build_from_points(points, &kernel_type, bandwidth);
        result.map(|()| estimator)
    }

    /// Creates a fallible `KernelEntropy` estimator with the default "box" kernel.
    ///
    /// # Errors
    ///
    /// See [`Self::try_new_with_kernel_type`].
    pub fn try_new(data: impl Into<KernelData>, bandwidth: f64) -> Result<Self, KernelError> {
        Self::try_new_with_kernel_type(data, "box".to_string(), bandwidth)
    }

    /// Creates a new KernelEntropy estimator with a specified kernel type.
    ///
    /// This compatibility constructor never panics: invalid input is retained as
    /// a deferred [`KernelError`] in [`Self::validation_error`], and density
    /// evaluation returns NaN arrays instead of proceeding. Prefer
    /// [`Self::try_new_with_kernel_type`] to receive the structured error.
    pub fn new_with_kernel_type(
        data: impl Into<KernelData>,
        kernel_type: String,
        bandwidth: f64,
    ) -> Self {
        let data = data.into();
        let (n_hint, points_result) = Self::collect_points(&data);
        match points_result {
            Ok(points) => {
                let (estimator, _) = Self::build_from_points(points, &kernel_type, bandwidth);
                estimator
            }
            Err(error) => Self::fallback_invalid_data(n_hint, kernel_type, bandwidth, error),
        }
    }

    /// Extracts validated finite points from `KernelData`, returning a sample
    /// count hint even when validation fails (used by compatibility fallbacks).
    fn collect_points(data: &KernelData) -> (usize, Result<Vec<[f64; K]>, KernelError>) {
        match data {
            KernelData::OneDimensional(arr) => {
                let n = arr.len();
                if K != 1 {
                    return (
                        n,
                        Err(KernelError::DimensionMismatch {
                            expected: K,
                            actual: 1,
                        }),
                    );
                }
                if n == 0 {
                    return (n, Err(KernelError::EmptyData));
                }
                let mut points = Vec::with_capacity(n);
                for (row, &value) in arr.iter().enumerate() {
                    if !value.is_finite() {
                        return (n, Err(KernelError::NonFiniteInput { row, column: 0 }));
                    }
                    let mut point = [0.0; K];
                    point[0] = value;
                    points.push(point);
                }
                (n, Ok(points))
            }
            KernelData::TwoDimensional(arr) => {
                let n = arr.nrows();
                if arr.ncols() != K {
                    return (
                        n,
                        Err(KernelError::DimensionMismatch {
                            expected: K,
                            actual: arr.ncols(),
                        }),
                    );
                }
                if n == 0 {
                    return (n, Err(KernelError::EmptyData));
                }
                let mut points = Vec::with_capacity(n);
                if let Some(slice) = arr.as_slice() {
                    for row in 0..n {
                        let mut point = [0.0; K];
                        for (col, point_val) in point.iter_mut().enumerate() {
                            let value = slice[row * K + col];
                            if !value.is_finite() {
                                return (n, Err(KernelError::NonFiniteInput { row, column: col }));
                            }
                            *point_val = value;
                        }
                        points.push(point);
                    }
                } else {
                    for row in 0..n {
                        let mut point = [0.0; K];
                        for (col, point_val) in point.iter_mut().enumerate() {
                            let value = arr[[row, col]];
                            if !value.is_finite() {
                                return (n, Err(KernelError::NonFiniteInput { row, column: col }));
                            }
                            *point_val = value;
                        }
                        points.push(point);
                    }
                }
                (n, Ok(points))
            }
        }
    }

    /// A one-point tree used only by deferred-error fallback estimators so that
    /// their fields always remain structurally valid without panicking.
    fn dummy_tree() -> KdTreeKernel<K> {
        KdTreeKernel::<K>::new_from_slice(&[[0.0; K]])
            .expect("a single finite point always builds a KD-tree")
    }

    fn fallback_invalid_data(
        n_samples: usize,
        kernel_type: String,
        bandwidth: f64,
        error: KernelError,
    ) -> Self {
        Self {
            points: Vec::new(),
            n_samples,
            kernel_type: kernel_type.to_lowercase(),
            bandwidth,
            tree: Self::dummy_tree(),
            std_devs: [0.0; K],
            cholesky_factor: None,
            max_eigenvalue: 0.0,
            mean: None,
            whitened_points: None,
            whitened_tree: None,
            gaussian_transform: None,
            validation_error: Some(error),
            force_cpu: false,
        }
    }

    fn compute_means_and_std_devs(points: &[[f64; K]]) -> ([f64; K], [f64; K]) {
        let mut means = [0.0; K];
        let mut std_devs = [0.0; K];
        for dim in 0..K {
            let mut mean = 0.0;
            let mut m2 = 0.0;
            let mut count = 0.0;
            for point in points {
                count += 1.0;
                let delta = point[dim] - mean;
                mean += delta / count;
                let delta2 = point[dim] - mean;
                m2 += delta * delta2;
            }
            means[dim] = mean;
            let variance = if count < 2.0 { 0.0 } else { m2 / (count - 1.0) };
            std_devs[dim] = variance.sqrt();
        }
        (means, std_devs)
    }

    fn build_from_points(
        points: Vec<[f64; K]>,
        kernel_type: &str,
        bandwidth: f64,
    ) -> (Self, Result<(), KernelError>) {
        Self::build_from_points_with(points, kernel_type, bandwidth, Self::build_gaussian_parts)
    }

    #[cfg(feature = "kernel-runtime")]
    fn build_from_points_with_threshold(
        points: Vec<[f64; K]>,
        kernel_type: &str,
        bandwidth: f64,
        eigen_threshold: f64,
    ) -> (Self, Result<(), KernelError>) {
        Self::build_from_points_with(
            points,
            kernel_type,
            bandwidth,
            |points, means, bandwidth| {
                Self::build_gaussian_parts_with_threshold(points, means, bandwidth, eigen_threshold)
            },
        )
    }

    fn build_from_points_with<G>(
        points: Vec<[f64; K]>,
        kernel_type: &str,
        bandwidth: f64,
        build_gaussian: G,
    ) -> (Self, Result<(), KernelError>)
    where
        G: FnOnce(&[[f64; K]], &[f64; K], f64) -> Result<GaussianParts<K>, KernelError>,
    {
        let n_samples = points.len();
        let (means, std_devs) = Self::compute_means_and_std_devs(&points);
        let raw_kernel_lower = kernel_type.to_lowercase();
        let config_result = validate_kernel_config(bandwidth, kernel_type);
        let normalized_kernel = match config_result {
            Ok(kernel) => kernel,
            Err(error) => {
                let estimator = Self {
                    points,
                    n_samples,
                    kernel_type: raw_kernel_lower,
                    bandwidth,
                    tree: Self::dummy_tree(),
                    std_devs,
                    cholesky_factor: None,
                    max_eigenvalue: 0.0,
                    mean: None,
                    whitened_points: None,
                    whitened_tree: None,
                    gaussian_transform: None,
                    validation_error: Some(error.clone()),
                    force_cpu: false,
                };
                return (estimator, Err(error));
            }
        };

        if normalized_kernel == "gaussian" {
            // Full-sum Gaussian density uses `whitened_points` directly and
            // never queries the original-space Kiddo tree, so skip building it
            // (a one-point placeholder keeps the public field structural).
            let tree = Self::dummy_tree();
            match build_gaussian(&points, &means, bandwidth) {
                Ok(parts) => {
                    let estimator = Self {
                        points,
                        n_samples,
                        kernel_type: normalized_kernel,
                        bandwidth,
                        tree,
                        std_devs,
                        cholesky_factor: parts.cholesky_factor,
                        max_eigenvalue: parts.max_eigenvalue,
                        mean: Some(means),
                        whitened_points: parts.whitened_points,
                        whitened_tree: None,
                        gaussian_transform: parts.gaussian_transform,
                        validation_error: None,
                        force_cpu: false,
                    };
                    (estimator, Ok(()))
                }
                Err(error) => {
                    let estimator = Self {
                        points,
                        n_samples,
                        kernel_type: normalized_kernel,
                        bandwidth,
                        tree,
                        std_devs,
                        cholesky_factor: None,
                        max_eigenvalue: 0.0,
                        mean: None,
                        whitened_points: None,
                        whitened_tree: None,
                        gaussian_transform: None,
                        validation_error: Some(error.clone()),
                        force_cpu: false,
                    };
                    (estimator, Err(error))
                }
            }
        } else {
            let tree = match KdTreeKernel::<K>::new_from_slice(&points) {
                Ok(tree) => tree,
                Err(error) => {
                    let kernel_error = KernelError::CovarianceFailed {
                        detail: format!("KD-tree construction failed: {error:?}"),
                    };
                    let estimator = Self {
                        points,
                        n_samples,
                        kernel_type: normalized_kernel,
                        bandwidth,
                        tree: Self::dummy_tree(),
                        std_devs,
                        cholesky_factor: None,
                        max_eigenvalue: 0.0,
                        mean: None,
                        whitened_points: None,
                        whitened_tree: None,
                        gaussian_transform: None,
                        validation_error: Some(kernel_error.clone()),
                        force_cpu: false,
                    };
                    return (estimator, Err(kernel_error));
                }
            };
            let max_std = std_devs.iter().cloned().fold(0.0f64, f64::max);
            let estimator = Self {
                points,
                n_samples,
                kernel_type: normalized_kernel,
                bandwidth,
                tree,
                std_devs,
                cholesky_factor: None,
                max_eigenvalue: (max_std * bandwidth).powi(2),
                mean: None,
                whitened_points: None,
                whitened_tree: None,
                gaussian_transform: None,
                validation_error: None,
                force_cpu: false,
            };
            (estimator, Ok(()))
        }
    }

    fn build_gaussian_parts(
        points: &[[f64; K]],
        means: &[f64; K],
        bandwidth: f64,
    ) -> Result<GaussianParts<K>, KernelError> {
        Self::build_gaussian_parts_with_filter(points, means, bandwidth, |value| {
            value > DEFAULT_GAUSSIAN_EIGEN_THRESHOLD
        })
    }

    #[cfg(feature = "kernel-runtime")]
    fn build_gaussian_parts_with_threshold(
        points: &[[f64; K]],
        means: &[f64; K],
        bandwidth: f64,
        eigen_threshold: f64,
    ) -> Result<GaussianParts<K>, KernelError> {
        Self::build_gaussian_parts_with_filter(points, means, bandwidth, |value| {
            value > eigen_threshold
        })
    }

    fn build_gaussian_parts_with_filter(
        points: &[[f64; K]],
        means: &[f64; K],
        bandwidth: f64,
        retain_eigenvalue: impl Fn(f64) -> bool,
    ) -> Result<GaussianParts<K>, KernelError> {
        let n_samples = points.len();
        if n_samples < 2 {
            return Err(KernelError::TooFewSamples {
                n_samples,
                minimum: 2,
            });
        }

        let mut data_for_cov = Array2::<f64>::zeros((K, n_samples));
        for (i, point) in points.iter().enumerate() {
            for dim in 0..K {
                data_for_cov[[dim, i]] = point[dim];
            }
        }
        let cov = data_for_cov
            .view()
            .cov(1.0)
            .map_err(|_| KernelError::CovarianceFailed {
                detail: "empty covariance input".to_string(),
            })?;

        // Python reference (`kde.py`) only applies eigen-rank reduction for d > 1.
        if K > 1 {
            let (eigenvalues, eigenvectors) =
                cov.eigh(UPLO::Lower)
                    .map_err(|error| KernelError::CovarianceFailed {
                        detail: format!("eigendecomposition failed: {error}"),
                    })?;
            let mut order: Vec<usize> = (0..K).collect();
            order.sort_by(|&a, &b| eigenvalues[b].total_cmp(&eigenvalues[a]));
            let retained: Vec<usize> = order
                .into_iter()
                .filter(|&idx| retain_eigenvalue(eigenvalues[idx]))
                .collect();
            if retained.is_empty() {
                return Err(KernelError::EffectiveRankZero);
            }
            let max_eig = eigenvalues
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max);
            let max_scaled = max_eig * bandwidth * bandwidth;
            if retained.len() < K {
                return Self::build_reduced_gaussian_parts(
                    points,
                    bandwidth,
                    &eigenvectors,
                    &retained,
                    max_scaled,
                );
            }
            Self::build_full_rank_gaussian_parts(points, means, &cov, bandwidth, max_scaled)
        } else {
            let variance = cov[[0, 0]];
            // Univariate Gaussian policy mirrors the multivariate rule (and the
            // Python reference's absolute eigen-threshold policy): a variance at
            // or below the rank threshold is rank zero, not only exact zero/negative.
            if !variance.is_finite() || !retain_eigenvalue(variance) {
                return Err(KernelError::EffectiveRankZero);
            }
            let max_scaled = variance * bandwidth * bandwidth;
            Self::build_full_rank_gaussian_parts(points, means, &cov, bandwidth, max_scaled)
        }
    }

    fn build_full_rank_gaussian_parts(
        points: &[[f64; K]],
        means: &[f64; K],
        cov: &Array2<f64>,
        bandwidth: f64,
        max_eigenvalue: f64,
    ) -> Result<GaussianParts<K>, KernelError> {
        // Factor bandwidth out of the covariance before Cholesky: the scaled
        // factor is L_h = L_0 * h, so factorizing the unscaled covariance
        // avoids intermediate `cov * h^2` overflow/underflow. Python's
        // `scipy.stats.gaussian_kde` uses the same unscaled factor and applies
        // the bandwidth during evaluation.
        let l = cov
            .cholesky(UPLO::Lower)
            .map_err(|error| KernelError::CholeskyFailed {
                detail: format!("{error}"),
            })?;
        let cholesky_flat: Vec<f64> = l.iter().copied().collect();
        let mut whitened_points = Vec::with_capacity(points.len());
        for point in points {
            let mut rhs = [0.0; K];
            for dim in 0..K {
                rhs[dim] = (point[dim] - means[dim]) / bandwidth;
            }
            let mut y = [0.0; K];
            forward_solve(&cholesky_flat, K, K, &rhs, &mut y)?;
            whitened_points.push(y);
        }
        Ok(GaussianParts {
            cholesky_factor: Some(cholesky_flat),
            whitened_points: Some(whitened_points),
            gaussian_transform: None,
            max_eigenvalue,
        })
    }

    fn build_reduced_gaussian_parts(
        points: &[[f64; K]],
        bandwidth: f64,
        eigenvectors: &Array2<f64>,
        retained: &[usize],
        max_eigenvalue: f64,
    ) -> Result<GaussianParts<K>, KernelError> {
        let effective_dim = retained.len();
        let n_samples = points.len();
        let mut projection = vec![0.0; effective_dim * K];
        for (component, &eigen_index) in retained.iter().enumerate() {
            for dim in 0..K {
                projection[component * K + dim] = eigenvectors[[dim, eigen_index]];
            }
        }

        let mut projected = Array2::<f64>::zeros((effective_dim, n_samples));
        let mut z_points = Vec::with_capacity(n_samples);
        for (i, point) in points.iter().enumerate() {
            let mut z = [0.0; K];
            for component in 0..effective_dim {
                let base = component * K;
                let mut acc = 0.0;
                for dim in 0..K {
                    acc += projection[base + dim] * point[dim];
                }
                z[component] = acc;
                projected[[component, i]] = acc;
            }
            z_points.push(z);
        }

        let projected_cov =
            projected
                .view()
                .cov(1.0)
                .map_err(|_| KernelError::CovarianceFailed {
                    detail: "empty projected covariance input".to_string(),
                })?;
        // Factor bandwidth out of projected covariance scaling too (see
        // full-rank path): Cholesky acts on the unscaled projected covariance.
        let l =
            projected_cov
                .cholesky(UPLO::Lower)
                .map_err(|error| KernelError::CholeskyFailed {
                    detail: format!("projected covariance: {error}"),
                })?;
        let projected_cholesky: Vec<f64> = l.iter().copied().collect();
        let normalization_factor = gaussian_normalization_from_unscaled_cholesky(
            &projected_cholesky,
            effective_dim,
            effective_dim,
            bandwidth,
        )
        .ok_or_else(|| KernelError::CovarianceFailed {
            detail: "invalid projected covariance Cholesky diagonal".to_string(),
        })?;

        let mut projected_mean = [0.0; K];
        for (component, mean_val) in projected_mean.iter_mut().enumerate().take(effective_dim) {
            let mut sum = 0.0;
            for i in 0..n_samples {
                sum += projected[[component, i]];
            }
            *mean_val = sum / n_samples as f64;
        }

        let mut whitened_points = Vec::with_capacity(n_samples);
        for z in &z_points {
            let mut rhs = [0.0; K];
            for component in 0..effective_dim {
                rhs[component] = (z[component] - projected_mean[component]) / bandwidth;
            }
            let mut y = [0.0; K];
            forward_solve(
                &projected_cholesky,
                effective_dim,
                effective_dim,
                &rhs,
                &mut y,
            )?;
            whitened_points.push(y);
        }
        Ok(GaussianParts {
            cholesky_factor: None,
            whitened_points: Some(whitened_points),
            gaussian_transform: Some(GaussianTransform {
                effective_dim,
                projection,
                projected_mean,
                projected_cholesky,
                normalization_factor,
            }),
            max_eigenvalue,
        })
    }

    /// Convenience constructor for 1D data
    ///
    /// # Arguments
    ///
    /// * `data` - One-dimensional data array
    /// * `kernel_type` - Type of kernel to use ("box" or "gaussian")
    /// * `bandwidth` - Bandwidth parameter
    ///
    /// Compatibility constructor: invalid input yields deferred validation state
    /// and NaN evaluation rather than panicking; see [`Self::try_new_1d`].
    pub fn new_1d(data: Array1<f64>, kernel_type: String, bandwidth: f64) -> Self {
        Self::new_with_kernel_type(KernelData::OneDimensional(data), kernel_type, bandwidth)
    }

    /// Fallible convenience constructor for 1D data.
    ///
    /// # Errors
    ///
    /// See [`Self::try_new_with_kernel_type`].
    pub fn try_new_1d(
        data: Array1<f64>,
        kernel_type: String,
        bandwidth: f64,
    ) -> Result<Self, KernelError> {
        Self::try_new_with_kernel_type(KernelData::OneDimensional(data), kernel_type, bandwidth)
    }

    /// Convenience constructor for 2D data
    ///
    /// # Arguments
    ///
    /// * `data` - Two-dimensional data array (rows = samples, columns = dimensions)
    /// * `kernel_type` - Type of kernel to use ("box" or "gaussian")
    /// * `bandwidth` - Bandwidth parameter
    ///
    /// Compatibility constructor: invalid input yields deferred validation state
    /// and NaN evaluation rather than panicking; see [`Self::try_new_2d`].
    pub fn new_2d(data: Array2<f64>, kernel_type: String, bandwidth: f64) -> Self {
        Self::new_with_kernel_type(KernelData::TwoDimensional(data), kernel_type, bandwidth)
    }

    /// Fallible convenience constructor for 2D data.
    ///
    /// # Errors
    ///
    /// See [`Self::try_new_with_kernel_type`].
    pub fn try_new_2d(
        data: Array2<f64>,
        kernel_type: String,
        bandwidth: f64,
    ) -> Result<Self, KernelError> {
        Self::try_new_with_kernel_type(KernelData::TwoDimensional(data), kernel_type, bandwidth)
    }

    /// Sets whether to force CPU implementation even if GPU support is available
    pub fn set_force_cpu(&mut self, force_cpu: bool) {
        self.force_cpu = force_cpu;
    }

    /// Calculates the squared Mahalanobis distance between two points
    ///
    /// If full covariance is available (for Gaussian kernel), it computes:
    /// d_M^2 = (p1 - p2)^T Σ_scaled^-1 (p1 - p2) = ||L^-1 (p1 - p2)||^2
    /// where L is the lower triangular Cholesky factor.
    ///
    /// If only diagonal covariance is available, it falls back to scaled Euclidean distance.
    pub fn calculate_mahalanobis_distance(&self, p1: &[f64; K], p2: &[f64; K]) -> f64 {
        if let Some(ref transform) = self.gaussian_transform {
            let r = transform.effective_dim;
            let mut projected_diff = [0.0; K];
            for (component, projected_val) in projected_diff.iter_mut().enumerate().take(r) {
                let base = component * K;
                let mut acc = 0.0;
                for (dim, &p1_dim) in p1.iter().enumerate() {
                    acc += transform.projection[base + dim] * (p1_dim - p2[dim]);
                }
                *projected_val = acc / self.bandwidth;
            }
            let mut z = [0.0; K];
            for i in 0..r {
                let base = i * r;
                let diag = transform.projected_cholesky[base + i];
                if !diag.is_finite() || diag == 0.0 {
                    return f64::NAN;
                }
                let mut sum = 0.0;
                for (j, &zj) in z.iter().enumerate().take(i) {
                    sum += transform.projected_cholesky[base + j] * zj;
                }
                z[i] = (projected_diff[i] - sum) / diag;
            }
            return (0..r).map(|i| z[i] * z[i]).sum();
        }
        if let Some(ref l) = self.cholesky_factor {
            // Solve L z = (p1 - p2) using forward substitution.
            // L is flat row-major (length K*K); with const generic K the loops unroll.
            let mut diff = [0.0; K];
            for dim in 0..K {
                diff[dim] = (p1[dim] - p2[dim]) / self.bandwidth;
            }

            let mut z = [0.0; K];
            for i in 0..K {
                let mut sum = 0.0;
                let base = i * K;
                for j in 0..i {
                    sum += l[base + j] * z[j];
                }
                let diag = l[base + i];
                if !diag.is_finite() || diag == 0.0 {
                    return f64::NAN;
                }
                z[i] = (diff[i] - sum) / diag;
            }

            // dist_sq = ||z||^2
            z.iter().map(|&val| val * val).sum()
        } else {
            // Fallback to diagonal scaled Euclidean distance
            let mut sum = 0.0;
            for dim in 0..K {
                let scale = self.bandwidth * self.std_devs[dim];
                if scale > 0.0 {
                    let diff = (p1[dim] - p2[dim]) / scale;
                    sum += diff * diff;
                } else {
                    let diff = (p1[dim] - p2[dim]) / self.bandwidth;
                    sum += diff * diff;
                }
            }
            sum
        }
    }

    fn check_validation(&self) -> Result<(), KernelError> {
        match &self.validation_error {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    fn nan_densities(&self) -> Array1<f64> {
        Array1::from_elem(self.n_samples, f64::NAN)
    }

    fn validate_query_points_slice(&self, points: &[[f64; K]]) -> Result<(), KernelError> {
        if points.is_empty() {
            return Err(KernelError::EmptyQueryPoints);
        }
        for (row, point) in points.iter().enumerate() {
            for (column, value) in point.iter().enumerate() {
                if !value.is_finite() {
                    return Err(KernelError::NonFiniteInput { row, column });
                }
            }
        }
        Ok(())
    }

    fn points_from_array2(&self, points: &Array2<f64>) -> Result<Vec<[f64; K]>, KernelError> {
        if points.ncols() != K {
            return Err(KernelError::DimensionMismatch {
                expected: K,
                actual: points.ncols(),
            });
        }
        if points.nrows() == 0 {
            return Err(KernelError::EmptyQueryPoints);
        }
        let mut result = Vec::with_capacity(points.nrows());
        for row in 0..points.nrows() {
            let mut point = [0.0; K];
            for (column, point_val) in point.iter_mut().enumerate() {
                let value = points[[row, column]];
                if !value.is_finite() {
                    return Err(KernelError::NonFiniteInput { row, column });
                }
                *point_val = value;
            }
            result.push(point);
        }
        Ok(result)
    }

    /// Effective Gaussian dimensionality used for normalization (the retained
    /// PCA rank for rank-reduced models, or `K` for full-rank Gaussian models;
    /// `0` for box kernels).
    pub fn gaussian_effective_rank(&self) -> usize {
        if let Some(ref transform) = self.gaussian_transform {
            transform.effective_dim
        } else if self.kernel_type == "gaussian" && self.cholesky_factor.is_some() {
            K
        } else {
            0
        }
    }

    /// Computes the Gaussian density normalization factor
    /// `(2π)^(r/2) * ∏ᵢ(diag(L)ᵢ * bandwidth)`, where `L` is the stored
    /// unscaled Cholesky factor and `r` is the effective rank (density is
    /// divided by `N` times this factor).
    ///
    /// Returns `None` if the stored covariance factorization is invalid or
    /// missing, `Some(+inf)` when the scaled product overflows (zero-density
    /// model, matching Python), and `Some(0.0)` when it underflows.
    pub fn gaussian_normalization_factor(&self) -> Option<f64> {
        if self.kernel_type != "gaussian" || self.validation_error.is_some() {
            return None;
        }
        if let Some(ref transform) = self.gaussian_transform {
            let factor = transform.normalization_factor;
            return (!factor.is_nan() && factor >= 0.0).then_some(factor);
        }
        if let Some(ref l) = self.cholesky_factor {
            return gaussian_normalization_from_unscaled_cholesky(l, K, K, self.bandwidth);
        }
        gaussian_normalization_from_diagonals(
            self.std_devs.iter().map(|std_dev| std_dev.abs()),
            K,
            self.bandwidth,
        )
    }

    fn try_whiten_point(&self, point: &[f64; K]) -> Result<[f64; K], KernelError> {
        if let Some(ref transform) = self.gaussian_transform {
            let effective_dim = transform.effective_dim;
            let mut rhs = [0.0; K];
            for (component, rhs_val) in rhs.iter_mut().enumerate().take(effective_dim) {
                let base = component * K;
                let mut z = 0.0;
                for (dim, &point_dim) in point.iter().enumerate() {
                    z += transform.projection[base + dim] * point_dim;
                }
                *rhs_val = (z - transform.projected_mean[component]) / self.bandwidth;
            }
            let mut y = [0.0; K];
            forward_solve(
                &transform.projected_cholesky,
                effective_dim,
                effective_dim,
                &rhs,
                &mut y,
            )?;
            Ok(y)
        } else if let Some(ref l) = self.cholesky_factor {
            let mean = self.mean.ok_or_else(|| KernelError::CovarianceFailed {
                detail: "missing Gaussian mean".to_string(),
            })?;
            let mut rhs = [0.0; K];
            for dim in 0..K {
                rhs[dim] = (point[dim] - mean[dim]) / self.bandwidth;
            }
            let mut y = [0.0; K];
            forward_solve(l, K, K, &rhs, &mut y)?;
            Ok(y)
        } else {
            Err(KernelError::CovarianceFailed {
                detail: "missing Gaussian whitening transform".to_string(),
            })
        }
    }

    /// Evaluates the kernel density estimate at arbitrary query points.
    ///
    /// Query points are rows of `points` with `K` columns. Unlike the legacy
    /// `CrossEntropy` trait path this never requires the query distribution to
    /// own a covariance decomposition.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError`] for invalid/degenerate stored estimators,
    /// dimension mismatches, non-finite inputs or empty query sets.
    pub fn try_evaluate_density_at_points(
        &self,
        points: &Array2<f64>,
    ) -> Result<Array1<f64>, KernelError> {
        self.check_validation()?;
        let points_vec = self.points_from_array2(points)?;
        self.validate_query_points_slice(&points_vec)?;
        self.try_evaluate_density_validated(&points_vec)
    }

    /// Alias for [`Self::try_evaluate_density_at_points`].
    pub fn evaluate_density_at_points(
        &self,
        points: &Array2<f64>,
    ) -> Result<Array1<f64>, KernelError> {
        self.try_evaluate_density_at_points(points)
    }

    /// Evaluates the kernel density estimate at a validated slice of points.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError`] for invalid stored estimators, dimension checks
    /// applied by callers, non-finite or empty points.
    pub fn try_evaluate_density_at_points_slice(
        &self,
        points: &[[f64; K]],
    ) -> Result<Array1<f64>, KernelError> {
        self.check_validation()?;
        self.validate_query_points_slice(points)?;
        self.try_evaluate_density_validated(points)
    }

    /// Computes cross-entropy `H(P || Q) = -1/N_P * sum_{x in P} ln q(x)`
    /// where `self` models `Q` and `p_points` supplies the `P` points.
    ///
    /// Points where `q(x) == 0` contribute zero to the log sum (matching the
    /// Python reference) while still counting in the `1/N_P` denominator. Only
    /// `self` needs a covariance model; `p_points` are raw query rows.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError`] for invalid/degenerate `self`, dimension
    /// mismatches, non-finite query points or empty `p_points`.
    pub fn try_cross_entropy_at_points(&self, p_points: &Array2<f64>) -> Result<f64, KernelError> {
        self.check_validation()?;
        let points_vec = self.points_from_array2(p_points)?;
        self.validate_query_points_slice(&points_vec)?;
        self.try_cross_entropy_at_validated_points(&points_vec)
    }

    /// Alias for [`Self::try_cross_entropy_at_points`].
    pub fn cross_entropy_at_points(&self, p_points: &Array2<f64>) -> Result<f64, KernelError> {
        self.try_cross_entropy_at_points(p_points)
    }

    /// Same as [`Self::try_cross_entropy_at_points`] for point slices; used by
    /// the legacy [`CrossEntropy`] trait implementation.
    pub fn try_cross_entropy_at_points_slice(
        &self,
        p_points: &[[f64; K]],
    ) -> Result<f64, KernelError> {
        self.check_validation()?;
        self.validate_query_points_slice(p_points)?;
        self.try_cross_entropy_at_validated_points(p_points)
    }

    fn try_cross_entropy_at_validated_points(
        &self,
        p_points: &[[f64; K]],
    ) -> Result<f64, KernelError> {
        let densities = self.try_evaluate_density_validated(p_points)?;
        let mut sum_ln_q = 0.0;
        for density in densities.iter() {
            if *density > 0.0 {
                sum_ln_q += density.ln();
            }
        }
        Ok(-sum_ln_q / densities.len() as f64)
    }

    fn try_evaluate_density_validated(
        &self,
        points: &[[f64; K]],
    ) -> Result<Array1<f64>, KernelError> {
        match self.kernel_type.as_str() {
            "box" => self.try_box_density_at_points(points),
            "gaussian" => self.try_gaussian_density_at_points(points),
            other => Err(KernelError::UnsupportedKernel {
                kernel_type: other.to_string(),
            }),
        }
    }

    fn try_box_density_at_points(&self, points: &[[f64; K]]) -> Result<Array1<f64>, KernelError> {
        if self.n_samples == 0 {
            return Err(KernelError::EmptyData);
        }
        let volume = self.bandwidth.powi(K as i32);
        let n_volume = self.n_samples as f64 * volume;
        if !n_volume.is_finite() || n_volume <= 0.0 {
            return Err(KernelError::InvalidBandwidth {
                bandwidth: self.bandwidth,
            });
        }
        // Exact inclusive Chebyshev distance: no added epsilon. This matches
        // SciPy's `query_ball_point(..., r=bandwidth/2, p=inf)` boundary
        // semantics (including floating-point boundary decisions).
        let r = self.bandwidth / 2.0;

        #[cfg(feature = "parallel")]
        if points.len() >= PARALLEL_DENSITY_MIN_QUERIES && rayon::current_num_threads() > 1 {
            return Ok(parallel_chunked_queries(
                points.len(),
                || self.tree.create_scratch::<Chebyshev<f64>>(),
                |scratch, i| {
                    let mut count = 0usize;
                    self.tree
                        .query(&points[i])
                        .within::<Chebyshev<f64>>(r)
                        .unsorted()
                        .with_scratch(scratch)
                        .visit(|_| count += 1);
                    count as f64 / n_volume
                },
            ));
        }

        let mut densities = Array1::<f64>::zeros(points.len());
        let mut scratch = Default::default();
        for (i, query_point) in points.iter().enumerate() {
            let mut count = 0usize;
            self.tree
                .query(query_point)
                .within::<Chebyshev<f64>>(r)
                .unsorted()
                .with_scratch(&mut scratch)
                .visit(|_| count += 1);
            densities[i] = count as f64 / n_volume;
        }
        Ok(densities)
    }

    fn try_gaussian_density_at_points(
        &self,
        points: &[[f64; K]],
    ) -> Result<Array1<f64>, KernelError> {
        if self.n_samples == 0 {
            return Err(KernelError::EmptyData);
        }
        let normalization_factor =
            self.gaussian_normalization_factor()
                .ok_or_else(|| KernelError::CovarianceFailed {
                    detail: "missing or invalid Gaussian normalization".to_string(),
                })?;
        let normalization = self.n_samples as f64 * normalization_factor;
        if normalization.is_nan() || normalization < 0.0 {
            return Err(KernelError::CovarianceFailed {
                detail: "invalid Gaussian normalization".to_string(),
            });
        }
        if normalization.is_infinite() {
            // The normalization factor overflowed while the scaled covariance
            // is finite (e.g. large-scale 2-D data with a huge bandwidth).
            // Python's log-space evaluation underflows every density to 0.0;
            // zero densities then give zero entropy via the local-value rule.
            return Ok(Array1::zeros(points.len()));
        }
        if normalization == 0.0 {
            // Bandwidth/scaling underflowed the normalization to zero. Python
            // (SciPy) yields NaN densities here; the local-entropy mapping and
            // runtime entropy formula both turn NaN densities into 0.
            return Ok(Array1::from_elem(points.len(), f64::NAN));
        }
        if self.whitened_points.is_some()
            && (self.gaussian_transform.is_some() || self.cholesky_factor.is_some())
        {
            self.try_gaussian_whitened_density_at_points(points, normalization)
        } else {
            self.try_gaussian_mahalanobis_density_at_points(points, normalization)
        }
    }

    /// Effective Gaussian dimensions carried by stored whitened points
    /// (retained PCA rank for rank-reduced models, `K` otherwise).
    pub(crate) fn gaussian_density_dimension(&self) -> usize {
        match &self.gaussian_transform {
            Some(transform) => transform.effective_dim.min(K),
            None => K,
        }
    }

    #[inline]
    fn gaussian_whitened_sum_full(query: &[f64; K], candidates: &[[f64; K]]) -> f64 {
        let mut sum_k = 0.0;
        for candidate in candidates {
            let mut dist_sq = 0.0;
            for dim in 0..K {
                let diff = query[dim] - candidate[dim];
                dist_sq += diff * diff;
            }
            sum_k += (-0.5 * dist_sq).exp();
        }
        sum_k
    }

    #[inline]
    fn gaussian_whitened_sum_reduced(
        query: &[f64; K],
        candidates: &[[f64; K]],
        dimensions: usize,
    ) -> f64 {
        let query = &query[..dimensions];
        let mut sum_k = 0.0;
        for candidate in candidates {
            let candidate = &candidate[..dimensions];
            let mut dist_sq = 0.0;
            for dim in 0..dimensions {
                let diff = query[dim] - candidate[dim];
                dist_sq += diff * diff;
            }
            sum_k += (-0.5 * dist_sq).exp();
        }
        sum_k
    }

    /// Full Gaussian sum at one whitened query. Rank-reduced models only loop
    /// over the retained PCA dimensions instead of the padded trailing zeros;
    /// full-rank models keep the const-`K` loop.
    #[inline]
    fn gaussian_whitened_sum(query: &[f64; K], candidates: &[[f64; K]], dimensions: usize) -> f64 {
        if dimensions == K {
            Self::gaussian_whitened_sum_full(query, candidates)
        } else {
            Self::gaussian_whitened_sum_reduced(query, candidates, dimensions)
        }
    }

    fn gaussian_whitened_density_from_queries(
        &self,
        queries: &[[f64; K]],
        candidates: &[[f64; K]],
        dimensions: usize,
        normalization: f64,
    ) -> Array1<f64> {
        #[cfg(feature = "parallel")]
        if gaussian_parallel_eligible(queries.len(), candidates.len(), dimensions) {
            return parallel_chunked_queries(
                queries.len(),
                || (),
                |_, i| {
                    Self::gaussian_whitened_sum(&queries[i], candidates, dimensions) / normalization
                },
            );
        }

        let mut densities = Array1::<f64>::zeros(queries.len());
        for (i, query) in queries.iter().enumerate() {
            densities[i] =
                Self::gaussian_whitened_sum(query, candidates, dimensions) / normalization;
        }
        densities
    }

    /// Full-sum Gaussian density in whitened space: every training point
    /// contributes (no radius truncation), matching SciPy/Python exactly.
    fn try_gaussian_whitened_density_at_points(
        &self,
        points: &[[f64; K]],
        normalization: f64,
    ) -> Result<Array1<f64>, KernelError> {
        let whitened_points =
            self.whitened_points
                .as_ref()
                .ok_or_else(|| KernelError::CovarianceFailed {
                    detail: "missing whitened Gaussian points".to_string(),
                })?;
        let dimensions = self.gaussian_density_dimension();

        // Self-evaluation: stored whitened training points already are the
        // whitened queries, so reuse them instead of whitening/allocating again.
        if points.len() == self.points.len() && std::ptr::eq(points.as_ptr(), self.points.as_ptr())
        {
            return Ok(self.gaussian_whitened_density_from_queries(
                whitened_points,
                whitened_points,
                dimensions,
                normalization,
            ));
        }

        #[cfg(feature = "parallel")]
        if gaussian_parallel_eligible(points.len(), whitened_points.len(), dimensions) {
            let mut query_whitened = Vec::with_capacity(points.len());
            for point in points {
                query_whitened.push(self.try_whiten_point(point)?);
            }
            return Ok(self.gaussian_whitened_density_from_queries(
                &query_whitened,
                whitened_points,
                dimensions,
                normalization,
            ));
        }

        // Sequential arbitrary queries: whiten one query into a stack array and
        // evaluate immediately, avoiding a temporary `Vec<[f64; K]>` of all queries.
        let mut densities = Array1::<f64>::zeros(points.len());
        for (i, point) in points.iter().enumerate() {
            let query = self.try_whiten_point(point)?;
            densities[i] =
                Self::gaussian_whitened_sum(&query, whitened_points, dimensions) / normalization;
        }
        Ok(densities)
    }

    /// Full-sum Gaussian density using the Mahalanobis fallback transform.
    fn try_gaussian_mahalanobis_density_at_points(
        &self,
        points: &[[f64; K]],
        normalization: f64,
    ) -> Result<Array1<f64>, KernelError> {
        #[cfg(feature = "parallel")]
        let dimensions = self.gaussian_density_dimension();
        #[cfg(feature = "parallel")]
        if gaussian_parallel_eligible(points.len(), self.points.len(), dimensions) {
            return Ok(parallel_chunked_queries(
                points.len(),
                || (),
                |_, i| {
                    let query = &points[i];
                    let mut sum_k = 0.0;
                    for candidate in &self.points {
                        let dist_sq = self.calculate_mahalanobis_distance(query, candidate);
                        sum_k += (-0.5 * dist_sq).exp();
                    }
                    sum_k / normalization
                },
            ));
        }

        let mut densities = Array1::<f64>::zeros(points.len());
        for (i, query) in points.iter().enumerate() {
            let mut sum_k = 0.0;
            for candidate in &self.points {
                let dist_sq = self.calculate_mahalanobis_distance(query, candidate);
                sum_k += (-0.5 * dist_sq).exp();
            }
            densities[i] = sum_k / normalization;
        }
        Ok(densities)
    }

    /// Fallible self-density evaluation used by the runtime-dimensional API.
    ///
    /// It keeps the same GPU gating and `force_cpu` behavior as
    /// [`Self::kde_probability_density`], but returns structured errors instead
    /// of silently converting a failed CPU evaluation into a NaN array. If a GPU
    /// path falls back internally to a NaN result, the fallible CPU path is
    /// re-run to surface the underlying [`KernelError`].
    #[cfg(feature = "kernel-runtime")]
    pub(crate) fn try_kde_probability_density(&self) -> Result<Array1<f64>, KernelError> {
        self.check_validation()?;
        #[cfg(feature = "gpu")]
        if !self.force_cpu {
            use crate::estimators::gpu::{gpu_min_points_box, gpu_min_points_gaussian};
            let gpu_density = if self.kernel_type == "box" && self.n_samples >= gpu_min_points_box()
            {
                Some(self.box_kernel_density_gpu())
            } else if self.kernel_type == "gaussian" && self.n_samples >= gpu_min_points_gaussian()
            {
                Some(self.gaussian_kernel_density_gpu())
            } else {
                None
            };
            if let Some(density) = gpu_density
                && !density.iter().any(|value| value.is_nan())
            {
                return Ok(density);
            }
        }
        match self.kernel_type.as_str() {
            "box" => self.try_box_density_at_points(&self.points),
            "gaussian" => self.try_gaussian_density_at_points(&self.points),
            other => Err(KernelError::UnsupportedKernel {
                kernel_type: other.to_string(),
            }),
        }
    }

    /// Computes local probability density values for each data point
    ///
    /// Note: The GPU size gates are adaptive (see `estimators::gpu`); their
    /// defaults are machine-relative crossover estimates tunable via the
    /// `INFOMEASURE_GPU_MIN_*` environment variables.
    pub fn kde_probability_density(&self) -> Array1<f64> {
        if self.validation_error.is_some() {
            return self.nan_densities();
        }
        #[cfg(feature = "gpu")]
        {
            use crate::estimators::gpu::{gpu_min_points_box, gpu_min_points_gaussian};
            if !self.force_cpu {
                if self.kernel_type == "box" && self.n_samples >= gpu_min_points_box() {
                    return self.box_kernel_density_gpu();
                } else if self.kernel_type == "gaussian"
                    && self.n_samples >= gpu_min_points_gaussian()
                {
                    return self.gaussian_kernel_density_gpu();
                }
            }
        }

        match self.kernel_type.as_str() {
            "box" => self.box_kernel_density_cpu(),
            "gaussian" => self.gaussian_kernel_density_cpu(),
            _ => self.nan_densities(),
        }
    }

    /// Internal method to compute density using box kernel on CPU
    ///
    /// Uses kiddo's public `.visit()` as a count-only query: only
    /// `count = candidates.len()` is needed, so no result Vec is materialised
    /// (the result-collection write/add/copy/push was ~26% of box kernel time).
    ///
    /// The Chebyshev query radius is exactly `bandwidth / 2` (inclusive), with
    /// no epsilon padding, matching SciPy's inclusive ball query.
    ///
    /// Queries are independent, so the loop is split across rayon workers above
    /// the `PARALLEL_DENSITY_MIN_QUERIES` threshold. The GPU tier (wgpu) still owns this
    /// computation above its size gate — see `kde_probability_density` — and this
    /// CPU path only runs when the gate declined (below the gate, no adapter, or
    /// K≥32). Benchmarks pin `RAYON_NUM_THREADS=1`, keeping the single-thread
    /// CPU track bit-identical to the sequential loop.
    pub fn box_kernel_density_cpu(&self) -> Array1<f64> {
        if self.validation_error.is_some() {
            return self.nan_densities();
        }
        self.try_box_density_at_points(&self.points)
            .unwrap_or_else(|_| self.nan_densities())
    }

    /// Internal method to compute density using Gaussian kernel on CPU.
    ///
    /// Evaluates the full Gaussian kernel sum (no radius truncation) with
    /// Python-compatible rank/PCA handling.
    pub fn gaussian_kernel_density_cpu(&self) -> Array1<f64> {
        if self.validation_error.is_some() {
            return self.nan_densities();
        }
        self.try_gaussian_density_at_points(&self.points)
            .unwrap_or_else(|_| self.nan_densities())
    }

    /// Mahalanobis-space Gaussian density (full sum over original coordinates),
    /// kept for parity tests against the whitened path and manual construction
    /// fallbacks.
    #[cfg(test)]
    fn gaussian_kernel_density_cpu_mahalanobis(&self) -> Array1<f64> {
        if self.validation_error.is_some() {
            return self.nan_densities();
        }
        let normalization_factor = match self.gaussian_normalization_factor() {
            Some(factor) => factor,
            None => return self.nan_densities(),
        };
        let normalization = self.n_samples as f64 * normalization_factor;
        self.try_gaussian_mahalanobis_density_at_points(&self.points, normalization)
            .unwrap_or_else(|_| self.nan_densities())
    }

    /// Computes local entropy values using a box (uniform) kernel
    pub fn box_kernel_local_values(&self) -> Array1<f64> {
        densities_to_local_entropy(
            self.kde_probability_density(),
            self.validation_error.is_some(),
        )
    }

    /// Computes local entropy values using a Gaussian kernel
    pub fn gaussian_kernel_local_values(&self) -> Array1<f64> {
        densities_to_local_entropy(
            self.kde_probability_density(),
            self.validation_error.is_some(),
        )
    }

    /// Computes local entropy values using a box (uniform) kernel (CPU only)
    pub fn box_kernel_local_values_cpu(&self) -> Array1<f64> {
        densities_to_local_entropy(
            self.box_kernel_density_cpu(),
            self.validation_error.is_some(),
        )
    }

    /// Computes local entropy values using a Gaussian kernel (CPU only)
    pub fn gaussian_kernel_local_values_cpu(&self) -> Array1<f64> {
        densities_to_local_entropy(
            self.gaussian_kernel_density_cpu(),
            self.validation_error.is_some(),
        )
    }

    /// Computes local entropy values using a box (uniform) kernel (LEGACY - DO NOT USE FOR NEW CODE)
    pub fn box_kernel_local_values_legacy(&self) -> Array1<f64> {
        if self.validation_error.is_some() {
            return Array1::from_elem(self.n_samples, f64::NAN);
        }
        // Calculate volume = bandwidth^d (where d = K)
        // This is the volume of the hypercube with side length = bandwidth
        let volume = self.bandwidth.powi(K as i32);

        // Normalization factor: N * volume
        // This is the denominator in the KDE formula: f̂(x) = (1/Nh^d) ∑ K((x - x_i)/h)
        // where K is the box kernel (uniform within the bandwidth)
        let n_volume = self.n_samples as f64 * volume;

        // Initialize array to store local entropy values
        let mut local_values = Array1::<f64>::zeros(self.n_samples);

        // Process points in batches of 4 (for f64x4) or 8 (for f64x8)
        let batch_size = 4;
        let num_batches = self.n_samples / batch_size;
        let mut scratch = Default::default();
        let mut capacity = 64;

        // Exact inclusive radius (no epsilon), matching SciPy's ball query.
        let r = self.bandwidth / 2.0;

        // Process complete batches
        for batch in 0..num_batches {
            let start_idx = batch * batch_size;

            for i in 0..batch_size {
                let idx = start_idx + i;
                let query_point = &self.points[idx];

                let count = self
                    .tree
                    .query(query_point)
                    .within::<Chebyshev<f64>>(r)
                    .unsorted()
                    .with_result_capacity(capacity)
                    .with_scratch(&mut scratch)
                    .execute()
                    .len();
                local_values[idx] = count as f64;
                if idx == 0 {
                    capacity = (count as f64 * 1.2) as usize;
                    if capacity == 0 {
                        capacity = 1;
                    }
                }
            }
        }

        // Process remaining points
        for i in (num_batches * batch_size)..self.n_samples {
            let query_point = &self.points[i];

            let count = self
                .tree
                .query(query_point)
                .within::<Chebyshev<f64>>(r)
                .unsorted()
                .with_result_capacity(capacity)
                .with_scratch(&mut scratch)
                .execute()
                .len();
            local_values[i] = count as f64;
        }

        local_values.mapv_inplace(|x| if x > 0.0 { -(x / n_volume).ln() } else { 0.0 });

        local_values
    }
}

/// Implementation of the LocalValues trait for KernelEntropy
///
/// This allows KernelEntropy to be used with the entropy estimation framework,
/// which expects implementors to provide local entropy values that can be
/// aggregated to compute the global entropy.
impl<const K: usize> GlobalValue for KernelEntropy<K> {
    fn global_value(&self) -> f64 {
        if self.validation_error.is_some() || self.n_samples == 0 || self.points.is_empty() {
            return f64::NAN;
        }
        mean_or_nan(&self.local_values())
    }
}

impl<const K: usize> LocalValues for KernelEntropy<K> {
    /// Computes the local entropy values for each data point
    ///
    /// This method dispatches to the appropriate kernel implementation based on
    /// the kernel_type specified during construction. It returns an array of
    /// local entropy values, one for each data point.
    ///
    /// # Returns
    ///
    /// An array of local entropy values. The mean of these values gives the
    /// global entropy estimate.
    ///
    /// # Notes
    ///
    /// - For the box kernel, local values represent the entropy contribution from
    ///   counting points within a hypercube centered at each data point.
    ///
    /// - For the Gaussian kernel, local values represent the entropy contribution
    ///   from a Gaussian-weighted sum of distances to neighboring points, with
    ///   bandwidth scaled by the standard deviation in each dimension.
    ///
    /// # GPU Acceleration
    ///
    /// When the `gpu` feature flag is enabled, both the Gaussian and box kernel
    /// calculations can use GPU acceleration, which provides significant performance
    /// improvements for large datasets and high-dimensional data:
    ///
    /// - **Gaussian Kernel**: GPU acceleration is used for datasets with 1200 or more points
    ///   on integrated GPUs (1000 on discrete cards).
    ///   For smaller datasets, the implementation automatically falls back to the CPU version.
    ///   Both CPU and GPU evaluate the full Gaussian sum; GPU computes in f32.
    ///
    /// - **Box Kernel**: GPU acceleration is used for datasets with 4000 or more points
    ///   on integrated GPUs (1000 on discrete cards).
    ///   For smaller datasets, the implementation automatically falls back to the CPU version
    ///   as the overhead of GPU setup outweighs the benefits for small data sizes.
    fn local_values(&self) -> Array1<f64> {
        // The implementation now uses the centralized kde_probability_density method
        // which handles CPU/GPU dispatching and kernel type selection.
        densities_to_local_entropy(
            self.kde_probability_density(),
            self.validation_error.is_some(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rstest::rstest;

    /// Build a KernelEntropy<2> with a hand-specified (flat row-major) Cholesky factor
    /// or None to exercise the diagonal fallback. The tree/points are not used by
    /// `calculate_mahalanobis_distance`.
    fn kernel_2d(
        cholesky: Option<Vec<f64>>,
        std_devs: [f64; 2],
        bandwidth: f64,
    ) -> KernelEntropy<2> {
        let points = vec![[0.0, 0.0], [1.0, 1.0]];
        let tree = KdTreeKernel::<2>::new_from_slice(&points).unwrap();
        KernelEntropy {
            points,
            n_samples: 2,
            kernel_type: "gaussian".to_string(),
            bandwidth,
            tree,
            std_devs,
            cholesky_factor: cholesky,
            max_eigenvalue: 1.0,
            mean: None,
            whitened_points: None,
            whitened_tree: None,
            gaussian_transform: None,
            validation_error: None,
            force_cpu: false,
        }
    }

    /// Diagonal Cholesky L = [[a, 0], [0, b]]: d_M^2 = (dx/a)^2 + (dy/b)^2.
    /// Flat row-major: [a, 0.0, 0.0, b].
    #[rstest]
    #[case([0.0, 0.0], [3.0, 4.0], vec![2.0, 0.0, 0.0, 4.0], 3.25)]
    #[case([1.0, 1.0], [2.0, 3.0], vec![2.0, 0.0, 0.0, 4.0], 0.5)]
    #[case([0.0, 0.0], [1.0, 0.0], vec![2.0, 0.0, 0.0, 4.0], 0.25)]
    #[case([0.0, 0.0], [3.0, 4.0], vec![5.0, 0.0, 0.0, 1.0], 0.36 + 16.0)]
    fn mahalanobis_diagonal_cholesky(
        #[case] p1: [f64; 2],
        #[case] p2: [f64; 2],
        #[case] l: Vec<f64>,
        #[case] expected: f64,
    ) {
        let kernel = kernel_2d(Some(l), [1.0, 1.0], 1.0);
        assert_relative_eq!(
            kernel.calculate_mahalanobis_distance(&p1, &p2),
            expected,
            epsilon = 1e-12
        );
    }

    /// Full lower-triangular Cholesky L = [[a, 0], [c, b]] exercises the flat
    /// forward-substitution indexing across both rows. Flat row-major: [a, 0.0, c, b].
    #[rstest]
    #[case([0.0, 0.0], [4.0, 8.0], vec![2.0, 0.0, 1.0, 4.0], 4.0 + 2.25)]
    #[case([0.0, 0.0], [0.0, 8.0], vec![2.0, 0.0, 1.0, 4.0], 4.0)]
    #[case([0.0, 0.0], [2.0, 6.0], vec![2.0, 0.0, 1.0, 4.0], 1.0 + 1.5625)]
    #[case([0.0, 0.0], [3.0, 6.0], vec![3.0, 0.0, 2.0, 2.0], 1.0 + 4.0)]
    fn mahalanobis_full_cholesky(
        #[case] p1: [f64; 2],
        #[case] p2: [f64; 2],
        #[case] l: Vec<f64>,
        #[case] expected: f64,
    ) {
        let kernel = kernel_2d(Some(l), [1.0, 1.0], 1.0);
        assert_relative_eq!(
            kernel.calculate_mahalanobis_distance(&p1, &p2),
            expected,
            epsilon = 1e-12
        );
    }

    /// Fallback (cholesky_factor = None): scaled Euclidean with scale = bandwidth * std_dev.
    #[rstest]
    #[case([0.0, 0.0], [3.0, 4.0], [1.0, 1.0], 1.0, 25.0)]
    #[case([0.0, 0.0], [1.0, 1.0], [1.0, 1.0], 1.0, 2.0)]
    #[case([2.0, 2.0], [2.0, 6.0], [1.0, 1.0], 1.0, 16.0)]
    #[case([0.0, 0.0], [2.0, 4.0], [1.0, 1.0], 2.0, 5.0)]
    #[case([0.0, 0.0], [6.0, 0.0], [1.0, 2.0], 1.0, 36.0)]
    fn mahalanobis_diagonal_fallback(
        #[case] p1: [f64; 2],
        #[case] p2: [f64; 2],
        #[case] std_devs: [f64; 2],
        #[case] bandwidth: f64,
        #[case] expected: f64,
    ) {
        let kernel = kernel_2d(None, std_devs, bandwidth);
        assert_relative_eq!(
            kernel.calculate_mahalanobis_distance(&p1, &p2),
            expected,
            epsilon = 1e-12
        );
    }

    /// The Mahalanobis distance is symmetric: d(p1, p2) == d(p2, p1).
    #[test]
    fn mahalanobis_symmetric() {
        let kernel = kernel_2d(Some(vec![2.0, 1.0, 0.0, 4.0]), [1.0, 1.0], 1.0);
        let pairs = [
            ([0.0, 0.0], [4.0, 8.0]),
            ([1.5, -2.0], [-3.0, 7.25]),
            ([0.1, 0.2], [-9.0, 1.0]),
        ];
        for (p1, p2) in pairs {
            let d12 = kernel.calculate_mahalanobis_distance(&p1, &p2);
            let d21 = kernel.calculate_mahalanobis_distance(&p2, &p1);
            assert_relative_eq!(d12, d21, epsilon = 1e-12);
        }
    }

    /// The whitened-space density path must reproduce the Mahalanobis
    /// forward-substitution path to fp rounding (the transform is an isometry for
    /// the Mahalanobis metric), for well-conditioned data.
    #[rstest]
    fn whitened_density_matches_mahalanobis(#[values(100, 500)] n: usize) {
        use rand::SeedableRng;
        use rand::distributions::Distribution;
        use rand::rngs::StdRng;
        use rand_distr::Normal;

        type Case = (u64, [f64; 2], [f64; 2], f64, f64);
        let cases: [Case; 3] = [
            (42u64, [0.0, 0.0], [1.0, 1.0], 0.0, 0.9),
            (7u64, [3.0, -2.0], [1.0, 1.0], 0.6, 0.5),
            (99u64, [-5.0, 8.0], [0.25, 4.0], -0.8, 1.0),
        ];

        for (seed, mean, var, corr, bw) in cases {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut data = Array2::<f64>::zeros((n, 2));
            let zx = Normal::new(0.0, var[0].sqrt()).unwrap();
            let zy = Normal::new(0.0, var[1].sqrt()).unwrap();
            for i in 0..n {
                let x = zx.sample(&mut rng);
                let y = corr * x + (1.0 - corr * corr).sqrt() * zy.sample(&mut rng);
                data[[i, 0]] = x + mean[0];
                data[[i, 1]] = y + mean[1];
            }
            let kernel = KernelEntropy::<2>::new_2d(data, "gaussian".to_string(), bw);
            let densities_w = kernel.gaussian_kernel_density_cpu();
            let densities_m = kernel.gaussian_kernel_density_cpu_mahalanobis();
            for i in 0..n {
                assert_relative_eq!(
                    densities_w[i],
                    densities_m[i],
                    max_relative = 1e-9,
                    epsilon = 1e-12
                );
            }
        }
    }

    /// Deterministic 2-D data with a well-conditioned covariance (LCG; no RNG dep).
    fn lcg_points(n: usize, seed: u64) -> Array2<f64> {
        let mut state = seed | 1;
        let mut data = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            let mut draw = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64) / ((1u64 << 53) as f64)
            };
            data[[i, 0]] = draw();
            data[[i, 1]] = 0.5 * draw() + 0.25;
        }
        data
    }

    /// The per-query density loops split across rayon workers above the
    /// `PARALLEL_DENSITY_MIN_QUERIES` threshold when the `parallel` feature is on. Each
    /// query writes one independent output, so the result must equal a
    /// straightforward sequential brute force (to fp tolerance) — pinning both
    /// the chunked and the sequential fallback path and catching a data race.
    /// `n` spans both sides of the threshold; CPU is forced so the GPU gate
    /// never intercepts.
    #[rstest]
    fn density_matches_bruteforce(
        #[values("box", "gaussian")] kernel_type: &str,
        #[values(400, 600, 1100)] n: usize,
    ) {
        let bw = 0.5;
        let data = lcg_points(n, 0x1234_5678_9abc_def0);
        let mut est = KernelEntropy::<2>::new_2d(data.clone(), kernel_type.to_string(), bw);
        est.set_force_cpu(true);
        let got = est.kde_probability_density();

        let points: Vec<[f64; 2]> = (0..n).map(|i| [data[[i, 0]], data[[i, 1]]]).collect();
        let mut want = vec![0.0f64; n];

        if kernel_type == "box" {
            let r = bw / 2.0;
            let n_volume = n as f64 * bw.powi(2);
            for (i, qi) in points.iter().enumerate() {
                let count = points
                    .iter()
                    .filter(|qj| (qi[0] - qj[0]).abs().max((qi[1] - qj[1]).abs()) <= r)
                    .count();
                want[i] = count as f64 / n_volume;
            }
        } else {
            let l = est
                .cholesky_factor
                .clone()
                .expect("gaussian has a Cholesky factor");
            let mean = est.mean.expect("gaussian has a mean");
            let whiten = |p: &[f64; 2]| -> [f64; 2] {
                let mut y = [0.0; 2];
                for i in 0..2 {
                    let base = i * 2;
                    let mut sum = 0.0;
                    for j in 0..i {
                        sum += l[base + j] * y[j];
                    }
                    y[i] = ((p[i] - mean[i]) / bw - sum) / l[base + i];
                }
                y
            };
            let y: Vec<[f64; 2]> = points.iter().map(whiten).collect();
            let det = l[0] * l[3];
            let normalization = n as f64 * 2.0 * std::f64::consts::PI * det * bw * bw;
            for (i, yi) in y.iter().enumerate() {
                let sum: f64 = y
                    .iter()
                    .map(|yj| {
                        let d = (yi[0] - yj[0]).powi(2) + (yi[1] - yj[1]).powi(2);
                        (-0.5 * d).exp()
                    })
                    .sum();
                want[i] = sum / normalization;
            }
        }

        for i in 0..n {
            let diff = (got[i] - want[i]).abs();
            assert!(
                diff <= 1e-9 * want[i].abs().max(1.0),
                "density mismatch at {i} ({kernel_type}, n={n}): got {}, want {}",
                got[i],
                want[i]
            );
        }
    }

    #[test]
    fn prepared_draw_invalid_wrappers_return_none() {
        use crate::estimators::stats::TestMethod;

        let empty_series: Vec<Array2<f64>> = Vec::new();
        let mi_empty =
            KernelMutualInformation2::<2, 1, 1>::new(&empty_series, "box".to_string(), 1.0);
        assert!(mi_empty.prepared_draw(TestMethod::Permutation).is_none());

        let one = Array2::<f64>::zeros((4, 1));
        let two = Array2::<f64>::zeros((3, 1));
        let mismatched_mi = KernelMutualInformation2::<2, 1, 1>::new(
            &[one.clone(), two.clone()],
            "box".to_string(),
            1.0,
        );
        assert!(
            mismatched_mi
                .prepared_draw(TestMethod::Permutation)
                .is_none()
        );

        let cmi_empty = KernelConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
            &empty_series,
            &one,
            "box".to_string(),
            1.0,
        );
        assert!(cmi_empty.prepared_draw(TestMethod::Permutation).is_none());
        let cmi_bad_cond = KernelConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
            &[one.clone(), one.clone()],
            &two,
            "box".to_string(),
            1.0,
        );
        assert!(
            cmi_bad_cond
                .prepared_draw(TestMethod::Permutation)
                .is_none()
        );

        let empty = Array2::<f64>::zeros((0, 1));
        let short = Array2::<f64>::zeros((1, 1));
        let te_empty = crate::new_kernel_te!(&empty, &empty, 1, 1, 1, 1, 1, "box".to_string(), 1.0);
        assert!(te_empty.prepared_draw(TestMethod::Permutation).is_none());
        let te_short = crate::new_kernel_te!(&short, &short, 1, 1, 1, 1, 1, "box".to_string(), 1.0);
        assert!(te_short.prepared_draw(TestMethod::Permutation).is_none());

        let cte_empty = crate::new_kernel_cte!(
            &empty,
            &empty,
            &empty,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            "box".to_string(),
            1.0
        );
        assert!(cte_empty.prepared_draw(TestMethod::Permutation).is_none());
        let cte_short = crate::new_kernel_cte!(
            &short,
            &short,
            &short,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            "box".to_string(),
            1.0
        );
        assert!(cte_short.prepared_draw(TestMethod::Permutation).is_none());
    }

    #[test]
    fn wrapper_force_cpu_reaches_internal_kernel_estimators() {
        let a = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 0.0, 1.0]).unwrap();
        let b = Array2::from_shape_vec((4, 1), vec![1.0, 0.0, 1.0, 0.0]).unwrap();

        let mut mi = KernelMutualInformation2::<2, 1, 1>::new(
            &[a.clone(), b.clone()],
            "box".to_string(),
            1.0,
        );
        assert!(!mi.new_est::<1>(a.clone()).force_cpu);
        mi.set_force_cpu(true);
        assert!(mi.new_est::<1>(a.clone()).force_cpu);

        let mut cmi = KernelConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
            &[a.clone(), b.clone()],
            &a,
            "box".to_string(),
            1.0,
        );
        assert!(!cmi.new_est::<1>(a.clone()).force_cpu);
        cmi.set_force_cpu(true);
        assert!(cmi.new_est::<1>(a.clone()).force_cpu);

        let mut te = crate::new_kernel_te!(&a, &b, 1, 1, 1, 1, 1, "box".to_string(), 1.0);
        te.set_force_cpu(true);
        assert!(te.new_est::<1>(a.clone()).force_cpu);

        let mut cte =
            crate::new_kernel_cte!(&a, &b, &a, 1, 1, 1, 1, 1, 1, 1, "box".to_string(), 1.0);
        cte.set_force_cpu(true);
        assert!(cte.new_est::<1>(a.clone()).force_cpu);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_batch_rejects_invalid_compatibility_sources() {
        let invalid = KernelEntropy::<1>::new(Array1::from(vec![0.0; 5000]), 0.0);
        assert!(matches!(
            invalid.validation_error,
            Some(KernelError::InvalidBandwidth { .. })
        ));
        assert!(invalid.try_density_job().is_none());
        let sources: Vec<Box<dyn DensityJobSource>> = vec![Box::new(invalid)];
        assert!(
            crate::estimators::approaches::kernel::kernel_gpu::try_density_batch(&sources)
                .is_none()
        );
        let densities = batched_or_individual(&sources);
        assert_eq!(densities.len(), 1);
        assert_eq!(densities[0].len(), 5000);
        assert!(densities[0].iter().all(|v| v.is_nan()));

        let nonfinite = KernelEntropy::<1>::new(Array1::from(vec![f64::NAN; 5000]), 1.0);
        assert!(matches!(
            nonfinite.validation_error,
            Some(KernelError::NonFiniteInput { .. })
        ));
        assert!(nonfinite.try_density_job().is_none());
    }
}
