// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Jensen–Shannon divergence (JSD)
//!
//! JSD is the symmetric, bounded divergence obtained by comparing each
//! distribution to their mixture $M = \sum_i \pi_i P_i$:
//!
//! $$JS_{\pi}(P_1, \dots, P_n) = H\!\left(\sum_i \pi_i P_i\right)
//!     - \sum_i \pi_i H(P_i), \qquad \sum_i \pi_i = 1,$$
//!
//! with $0 \le JS_{\pi} \le \log_b(n)$ in base-$b$ units.
//!
//! Unlike [`kld`](super::kld), JSD is **not** a cross-entropy wrapper: it
//! requires a *mixture distribution* to be well defined. It is therefore
//! available only for estimators that expose a normalized
//! [`ProbabilityMass`](crate::estimators::traits::ProbabilityMass) (discrete,
//! Bayes, shrinkage, ordinal), or for continuous data through a pooled kernel
//! estimate ([`jsd_kernel_1d`] / [`jsd_kernel_nd`]). Differential and
//! generalized-entropy estimators (Kozachenko–Leonenko, Rényi, Tsallis) do not
//! admit a mixture in this sense and are excluded by construction.
//!
//! Results are in **nats**. Divide by $\ln(b)$ for base-$b$ units.
//!
//! Every entry point is fallible and validates its inputs:
//! - an empty input slice is [`JsdError::EmptyInputs`].
//! - a single distribution returns `Ok(0.0)` after validation.
//! - discrete weights must match the input count, be finite and non-negative,
//!   and have a finite positive sum.
//! - kernel inputs are validated (configuration, shapes, finiteness) before
//!   any pooled or marginal estimator is constructed. `jsd_kernel_nd::<0>`
//!   is rejected with [`JsdError::ZeroDimensions`].
//!
//! For kernel JSD, the pooled distribution is the input-order concatenation of
//! all samples, so the pooled kernel weights each input by its sample count,
//! while the marginal term averages the per-input kernel entropies with uniform
//! weights $1/n$. With unequal sample counts this is not a convex mixture of
//! the per-input distributions and the result may be negative.
//!
//! See the [JSD guide](crate::guide::jsd) for the theory.

use std::fmt;

use crate::estimators::approaches::kernel::{KernelEntropy, KernelError, validate_kernel_config};
use crate::estimators::traits::{GlobalValue, ProbabilityMass};
use ndarray::{Array1, Array2};
use rustc_hash::FxHashMap;

/// Errors returned by the Jensen–Shannon divergence entry points.
///
/// Invalid inputs never panic and are reported with the offending index or
/// value preserved in a structured variant.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum JsdError {
    /// No input distributions were supplied.
    EmptyInputs,
    /// The number of weights does not match the number of distributions.
    WeightsLengthMismatch {
        /// Number of distributions supplied.
        expected: usize,
        /// Number of weights supplied.
        actual: usize,
    },
    /// A weight is NaN or infinite.
    NonFiniteWeight {
        /// Position of the offending weight.
        index: usize,
        /// The rejected weight.
        value: f64,
    },
    /// A weight is finite but negative.
    NegativeWeight {
        /// Position of the offending weight.
        index: usize,
        /// The rejected weight.
        value: f64,
    },
    /// The weights do not have a finite positive sum.
    InvalidWeightSum {
        /// The computed sum of the supplied weights.
        sum: f64,
    },
    /// A kernel input contains no samples.
    EmptyData {
        /// Position of the empty input in the input slice.
        input: usize,
    },
    /// The `D` dimension parameter of [`jsd_kernel_nd`] is zero.
    ZeroDimensions,
    /// A kernel input has the wrong number of columns.
    DimensionMismatch {
        /// Position of the offending input in the input slice.
        input: usize,
        /// Number of dimensions expected by the estimator.
        expected: usize,
        /// Number of columns actually supplied.
        actual: usize,
    },
    /// A kernel input contains a NaN or infinite value.
    NonFiniteInput {
        /// Position of the offending input in the input slice.
        input: usize,
        /// Row index of the offending value.
        row: usize,
        /// Column index of the offending value (`0` for one-dimensional data).
        column: usize,
    },
    /// A kernel estimator rejected the configuration or data.
    Kernel(KernelError),
    /// The total sample count of all kernel inputs overflowed `usize`.
    SampleCountOverflow,
}

impl fmt::Display for JsdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInputs => write!(f, "JSD requires at least one input distribution"),
            Self::WeightsLengthMismatch { expected, actual } => write!(
                f,
                "weights length must match the number of distributions: expected {expected}, got {actual}"
            ),
            Self::NonFiniteWeight { index, value } => {
                write!(f, "weight at index {index} must be finite, got {value}")
            }
            Self::NegativeWeight { index, value } => {
                write!(
                    f,
                    "weight at index {index} must be non-negative, got {value}"
                )
            }
            Self::InvalidWeightSum { sum } => {
                write!(f, "weights must have a finite positive sum, got {sum}")
            }
            Self::EmptyData { input } => {
                write!(f, "JSD input {input} contains no samples")
            }
            Self::ZeroDimensions => {
                write!(f, "JSD kernel dimensionality must be at least 1, got 0")
            }
            Self::DimensionMismatch {
                input,
                expected,
                actual,
            } => write!(
                f,
                "JSD input {input} has {actual} columns, expected {expected}"
            ),
            Self::NonFiniteInput { input, row, column } => write!(
                f,
                "JSD input {input} contains a non-finite value at row {row}, column {column}"
            ),
            Self::Kernel(error) => write!(f, "kernel JSD failed: {error}"),
            Self::SampleCountOverflow => write!(f, "total sample count overflows usize"),
        }
    }
}

impl std::error::Error for JsdError {}

impl From<KernelError> for JsdError {
    fn from(error: KernelError) -> Self {
        Self::Kernel(error)
    }
}

/// Jensen–Shannon divergence between two or more distributions (nats).
///
/// `weights` are normalized to sum to one. Passing `None` selects uniform
/// weights. `Some` weights are strictly validated: they must have the same
/// length as `dists`, every value must be finite and non-negative (`-0.0` is
/// accepted as zero), and their sum must be finite and strictly positive. A
/// valid zero weight is allowed and excludes that distribution from the
/// mixture.
///
/// An empty `dists` slice returns [`JsdError::EmptyInputs`]. A single
/// distribution returns `Ok(0.0)` after weights have been validated. The
/// mixture pmf is built in a single pass over the union of the supports — no
/// intermediate arrays — and its entropy terms are summed in a deterministic
/// order.
///
/// # Errors
///
/// Returns [`JsdError`] if the input slice is empty or if `weights` is invalid
/// ([`JsdError::WeightsLengthMismatch`], [`JsdError::NonFiniteWeight`],
/// [`JsdError::NegativeWeight`], or [`JsdError::InvalidWeightSum`]).
///
/// # Example
///
/// ```rust
/// use infomeasure::estimators::entropy::Entropy;
/// use infomeasure::estimators::composite_measures::{JsdError, jsd};
/// use ndarray::array;
///
/// let p = Entropy::new_discrete(array![0, 0, 0, 1, 1, 2, 3, 4]);
/// let q = Entropy::new_discrete(array![0, 0, 1, 1, 1, 2, 2, 4]);
/// // Symmetric and bounded by ln(2) for two distributions.
/// let d = jsd(&[p, q], None).expect("valid JSD inputs");
/// assert!(d >= -1e-12 && d <= 2.0_f64.ln() + 1e-12);
///
/// // Invalid weights are rejected instead of silently falling back.
/// let p = Entropy::new_discrete(array![0, 0, 1, 1]);
/// let q = Entropy::new_discrete(array![0, 1, 1, 1]);
/// let err = jsd(&[p, q], Some(&[1.0, f64::NAN])).unwrap_err();
/// assert!(matches!(err, JsdError::NonFiniteWeight { index: 1, .. }));
/// ```
pub fn jsd<P: ProbabilityMass + GlobalValue>(
    dists: &[P],
    weights: Option<&[f64]>,
) -> Result<f64, JsdError> {
    if dists.is_empty() {
        return Err(JsdError::EmptyInputs);
    }
    let weights = validated_weights(weights, dists.len())?;
    if dists.len() == 1 {
        return Ok(0.0);
    }

    let mut marginal = 0.0_f64;
    let mut mixture: FxHashMap<P::Key, f64> = FxHashMap::default();
    for (index, estimator) in dists.iter().enumerate() {
        let w = weights.get(index);
        marginal += w * estimator.global_value();
        for (symbol, p) in estimator.pmf() {
            *mixture.entry(symbol).or_insert(0.0) += w * p;
        }
    }

    Ok(deterministic_mixture_entropy(&mixture) - marginal)
}

/// Jensen–Shannon divergence for 1D continuous data via a pooled kernel estimate.
///
/// The mixture distribution is the union of the samples, so a single
/// [`KernelEntropy`] is built over the concatenated data. This inherits the
/// crate's KD-tree, GPU and `parallel` acceleration paths.
///
/// Inputs are validated in order before any estimator is built: bandwidth and
/// kernel name, then each input's non-emptiness and finiteness. An empty input
/// slice returns [`JsdError::EmptyInputs`]. A single valid input returns
/// `Ok(0.0)` without constructing an estimator.
///
/// The pooled kernel is built from the input-order concatenation of all
/// samples, so its sample-weighted mixture is not necessarily convex with
/// respect to the per-input distributions. The marginal term averages the
/// per-input kernel entropies with uniform weights $1/n$. For unequal sample
/// counts this differs from weighting by sample count and the result may be
/// negative.
///
/// # Errors
///
/// Returns [`JsdError`] for empty inputs, invalid bandwidth or kernel
/// configuration ([`JsdError::Kernel`]), empty or non-finite data
/// ([`JsdError::EmptyData`], [`JsdError::NonFiniteInput`]), or kernel
/// construction/evaluation errors such as Gaussian sample/rank failures
/// wrapped as [`JsdError::Kernel`].
///
/// # Example
///
/// ```rust
/// use infomeasure::estimators::composite_measures::jsd_kernel_1d;
/// use ndarray::array;
///
/// let x = array![1.0, 2.0, 2.5, 4.0, 5.0];
/// let y = array![1.5, 2.2, 3.0, 4.4, 5.5];
/// let d = jsd_kernel_1d(&[x, y], 1.0, "gaussian").expect("valid kernel inputs");
/// assert!(d.is_finite());
/// ```
pub fn jsd_kernel_1d(
    dists: &[Array1<f64>],
    bandwidth: f64,
    kernel_type: &str,
) -> Result<f64, JsdError> {
    if dists.is_empty() {
        return Err(JsdError::EmptyInputs);
    }
    let kernel_type = validate_kernel_config(bandwidth, kernel_type)?;
    validate_kernel_inputs_1d(dists)?;
    if dists.len() == 1 {
        return Ok(0.0);
    }

    let pooled = pool_1d(dists)?;
    let h_pooled =
        KernelEntropy::<1>::try_new_with_kernel_type(pooled, kernel_type.clone(), bandwidth)?
            .global_value();

    let marginal_weight = 1.0 / dists.len() as f64;
    let mut marginal = 0.0_f64;
    for data in dists {
        let h = KernelEntropy::<1>::try_new_with_kernel_type(
            data.clone(),
            kernel_type.clone(),
            bandwidth,
        )?
        .global_value();
        marginal += marginal_weight * h;
    }

    Ok(h_pooled - marginal)
}

/// [`jsd_kernel_1d`] for `D`-dimensional data (`Array2` with rows = samples).
///
/// Inputs are validated in order before pooling. For each input, the column
/// count is checked against `D` before emptiness (matching kernel estimator
/// precedence), then every value is scanned for finiteness using row/column
/// indices. An empty input slice returns [`JsdError::EmptyInputs`]. A single
/// valid input returns `Ok(0.0)` without constructing an estimator.
///
/// As with [`jsd_kernel_1d`], pooled samples are concatenated in input order
/// while marginal entropies are averaged with uniform weights $1/n$. With
/// unequal sample counts the mixture weights are not sample-count weighted and
/// the result may be negative.
///
/// # Errors
///
/// Returns [`JsdError::ZeroDimensions`] when `D == 0` (before any other
/// validation), [`JsdError`] for empty inputs, invalid bandwidth or kernel
/// configuration, wrong input dimensions ([`JsdError::DimensionMismatch`]),
/// empty rows ([`JsdError::EmptyData`]), non-finite values
/// ([`JsdError::NonFiniteInput`]), or kernel construction/evaluation errors
/// wrapped as [`JsdError::Kernel`].
///
/// # Example
///
/// ```rust
/// use infomeasure::estimators::composite_measures::jsd_kernel_nd;
/// use ndarray::array;
///
/// let x = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
/// let y = array![[0.2, 0.1], [1.1, 0.9], [2.2, 1.8], [3.1, 2.9]];
/// let d = jsd_kernel_nd::<2>(&[x, y], 1.0, "gaussian").expect("valid kernel inputs");
/// assert!(d.is_finite());
/// ```
pub fn jsd_kernel_nd<const D: usize>(
    dists: &[Array2<f64>],
    bandwidth: f64,
    kernel_type: &str,
) -> Result<f64, JsdError> {
    if D == 0 {
        return Err(JsdError::ZeroDimensions);
    }
    if dists.is_empty() {
        return Err(JsdError::EmptyInputs);
    }
    let kernel_type = validate_kernel_config(bandwidth, kernel_type)?;
    validate_kernel_inputs_nd::<D>(dists)?;
    if dists.len() == 1 {
        return Ok(0.0);
    }

    let pooled = pool_nd::<D>(dists)?;
    let h_pooled =
        KernelEntropy::<D>::try_new_with_kernel_type(pooled, kernel_type.clone(), bandwidth)?
            .global_value();

    let marginal_weight = 1.0 / dists.len() as f64;
    let mut marginal = 0.0_f64;
    for data in dists {
        let h = KernelEntropy::<D>::try_new_with_kernel_type(
            data.clone(),
            kernel_type.clone(),
            bandwidth,
        )?
        .global_value();
        marginal += marginal_weight * h;
    }

    Ok(h_pooled - marginal)
}

/// Validated weights ready for lazy normalization.
///
/// Uniform weights need no storage. Explicit weights keep the input slice and
/// its validated sum, dividing on demand to avoid a heap allocation per call.
enum ValidatedWeights<'a> {
    Uniform(f64),
    Explicit { values: &'a [f64], sum: f64 },
}

impl ValidatedWeights<'_> {
    #[inline]
    fn get(&self, index: usize) -> f64 {
        match self {
            Self::Uniform(weight) => *weight,
            Self::Explicit { values, sum } => values[index] / *sum,
        }
    }
}

/// Validates user weights and prepares them for on-demand normalization.
///
/// `n` must be positive because callers reject empty input slices first.
fn validated_weights<'a>(
    weights: Option<&'a [f64]>,
    n: usize,
) -> Result<ValidatedWeights<'a>, JsdError> {
    let Some(values) = weights else {
        return Ok(ValidatedWeights::Uniform(1.0 / n as f64));
    };
    if values.len() != n {
        return Err(JsdError::WeightsLengthMismatch {
            expected: n,
            actual: values.len(),
        });
    }

    let mut sum = 0.0_f64;
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(JsdError::NonFiniteWeight { index, value });
        }
        if value < 0.0 {
            return Err(JsdError::NegativeWeight { index, value });
        }
        sum += value;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(JsdError::InvalidWeightSum { sum });
    }

    Ok(ValidatedWeights::Explicit { values, sum })
}

/// Small alphabet size handled without a heap allocation when summing mixture
/// entropy terms in deterministic sorted order.
const STACK_MIXTURE_TERMS: usize = 64;

/// Computes `-sum(m * ln(m))` over positive mixture masses in a deterministic
/// order independent of hash-map iteration.
#[inline]
fn deterministic_mixture_entropy<K>(mixture: &FxHashMap<K, f64>) -> f64 {
    if mixture.len() <= STACK_MIXTURE_TERMS {
        let mut terms = [0.0_f64; STACK_MIXTURE_TERMS];
        let mut len = 0usize;
        for &m in mixture.values() {
            if m > 0.0 {
                terms[len] = m * m.ln();
                len += 1;
            }
        }
        let terms = &mut terms[..len];
        terms.sort_unstable_by(|a, b| a.total_cmp(b));
        -terms.iter().sum::<f64>()
    } else {
        let mut terms: Vec<f64> = mixture
            .values()
            .copied()
            .filter(|&m| m > 0.0)
            .map(|m| m * m.ln())
            .collect();
        terms.sort_unstable_by(|a, b| a.total_cmp(b));
        -terms.into_iter().sum::<f64>()
    }
}

fn validate_kernel_inputs_1d(dists: &[Array1<f64>]) -> Result<(), JsdError> {
    for (input, data) in dists.iter().enumerate() {
        if data.is_empty() {
            return Err(JsdError::EmptyData { input });
        }
        for (row, &value) in data.iter().enumerate() {
            if !value.is_finite() {
                return Err(JsdError::NonFiniteInput {
                    input,
                    row,
                    column: 0,
                });
            }
        }
    }
    Ok(())
}

fn validate_kernel_inputs_nd<const D: usize>(dists: &[Array2<f64>]) -> Result<(), JsdError> {
    for (input, data) in dists.iter().enumerate() {
        if data.ncols() != D {
            return Err(JsdError::DimensionMismatch {
                input,
                expected: D,
                actual: data.ncols(),
            });
        }
        if data.nrows() == 0 {
            return Err(JsdError::EmptyData { input });
        }
        for row in 0..data.nrows() {
            for column in 0..D {
                if !data[[row, column]].is_finite() {
                    return Err(JsdError::NonFiniteInput { input, row, column });
                }
            }
        }
    }
    Ok(())
}

fn pool_1d(dists: &[Array1<f64>]) -> Result<Array1<f64>, JsdError> {
    let total = dists
        .iter()
        .try_fold(0usize, |acc, data| acc.checked_add(data.len()))
        .ok_or(JsdError::SampleCountOverflow)?;
    let mut pooled = Array1::<f64>::zeros(total);
    let mut offset = 0usize;
    for data in dists {
        let len = data.len();
        pooled
            .slice_mut(ndarray::s![offset..offset + len])
            .assign(data);
        offset += len;
    }
    Ok(pooled)
}

fn pool_nd<const D: usize>(dists: &[Array2<f64>]) -> Result<Array2<f64>, JsdError> {
    let total = dists
        .iter()
        .try_fold(0usize, |acc, data| acc.checked_add(data.nrows()))
        .ok_or(JsdError::SampleCountOverflow)?;
    let mut pooled = Array2::<f64>::zeros((total, D));
    let mut offset = 0usize;
    for data in dists {
        let rows = data.nrows();
        pooled
            .slice_mut(ndarray::s![offset..offset + rows, ..])
            .assign(data);
        offset += rows;
    }
    Ok(pooled)
}
