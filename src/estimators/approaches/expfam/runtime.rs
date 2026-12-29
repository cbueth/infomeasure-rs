// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Runtime-dimensional exponential-family API
//!
//! Enabled by the off-by-default `expfam-runtime` Cargo feature so core
//! consumers do not compile the 32 const-K runtime dispatch monomorphizations.
//!
//! This module is the additive, runtime-dimensional entry point for the
//! exponential-family estimators:
//!
//! - Kozachenko-Leonenko: [`kl_entropy`] (global and local) and
//!   [`kl_cross_entropy`] (global only);
//! - Rényi: [`renyi_entropy`], [`renyi_cross_entropy`], [`renyi_mi`],
//!   [`renyi_cmi`], [`renyi_te`] and [`renyi_cte`] (global only).
//! - Tsallis: [`tsallis_entropy`], [`tsallis_cross_entropy`], [`tsallis_mi`],
//!   [`tsallis_cmi`], [`tsallis_te`] and [`tsallis_cte`] (global only).
//! - KSG: [`ksg_mi`], [`ksg_cmi`], [`ksg_te`] and [`ksg_cte`] (global and
//!   local).
//!
//! Inputs are borrowed `ArrayView2<'_, f64>` blocks (rows = samples,
//! columns = dimensions). A single view is a simple entropy/cross-entropy
//! input; several views are concatenated in block order into one joint density
//! space. MI and CMI take one block (or several blocks) per data variable and,
//! for CMI, one or more condition blocks; all blocks must have the same row
//! count. TE takes source and destination block slices (each concatenated in
//! block order) and CTE additionally takes one or more condition blocks. See
//! the embedding note below. Each density space's runtime dimension
//! `K = 1..=32` is dispatched **once** through the shared const-K match to a
//! type-erased runtime handle, which reuses the existing const-generic
//! estimators and formulas
//! ([`KozachenkoLeonenkoEntropy`](crate::estimators::approaches::expfam::kozachenko_leonenko::KozachenkoLeonenkoEntropy),
//! [`RenyiEntropy`](crate::estimators::approaches::expfam::renyi::RenyiEntropy),
//! [`TsallisEntropy`](crate::estimators::approaches::expfam::tsallis::TsallisEntropy),
//! the shared KSG sorted-space neighbour counting and joint-radius helpers). No
//! Python/PyO3 dependency is involved.
//!
//! KSG MI generalizes the core 2..=6 variable formula to any number of variable
//! blocks (at least two, combined joint dimension at most [`MAX_DIMENSION`]).
//! KSG CMI takes exactly two data variable blocks plus condition blocks.
//! Rényi/Tsallis MI uses the same entropy-summation formula as the core
//! 2..=6 variable const estimators generalized to any `>= 2` variable blocks.
//! Rényi/Tsallis CMI similarly accepts any `>= 2` data variable blocks and one
//! or more condition blocks combined into one conditioning space `Z`, using
//! the Python entropy-combination formula `sum_i H(X_i, Z) - H(X_1, ..., X_m,
//! Z) - H(Z)`. KSG CMI keeps its two-data-variable semantics.
//!
//! ## Transfer entropy embedding
//!
//! TE/CTE use runtime histories (`src_hist_len`, `dest_hist_len`,
//! `cond_hist_len` for CTE) and `step_size` carried on the KSG/Rényi/Tsallis
//! configs (all default `1`). Embedding fields are validated by the entry
//! points that use them: TE validates `src_hist_len`, `dest_hist_len` and
//! `step_size` and ignores `cond_hist_len`, CTE validates all four, and
//! MI/CMI ignore all embedding fields. They match the core/Python
//! `te_observations`/`cte_observations` convention: `max_delay =
//! max(histories) * step_size`, base indices run from `max_delay` in
//! `step_size` steps, columns are oldest-first within each variable, and the
//! embedded sample count is `S = ceil((n - max_delay) / step_size)`. TE/CTE
//! entry points receive already `prop_time`/offset-sliced source/destination
//! (and condition) blocks. `prop_time` and offset handling remain
//! Python-owned. The embedded joint space dimension (source past, destination
//! future, destination past and, for CTE, condition past) is capped at
//! [`MAX_DIMENSION`]. Local KSG TE/CTE values have length `S` in base-index
//! order and their global value is their mean.
//!
//! ## Metrics, base scaling and values
//!
//! Metrics use the validated
//! [`MinkowskiP`](crate::estimators::approaches::common_nd::metric::MinkowskiP)
//! selector (`p = 1`, `2`, `3`,
//! `+inf`, or any finite `p >= 1`). The defaults match the const-generic
//! estimators: Chebyshev (`p = +inf`) for KL and KSG MI/CMI/TE/CTE, Euclidean
//! (`p = 2`) for Rényi/Tsallis. Metrics other than `p = 2`/`+inf` always run on
//! the CPU.
//!
//! For valid inputs and sample bounds, values follow the core/Python formulas
//! exactly, including base scaling:
//!
//! - KL and KSG MI/CMI/TE/CTE local/global values are divided by `ln(base)`.
//!   `base` must be finite, positive and not `1`.
//! - Rényi values use `ln(base)` in every branch; `base` must be finite,
//!   positive and not `1`.
//! - Tsallis with `q == 1` is the Shannon branch and uses `ln(base)`; `base`
//!   must be finite, positive and not `1`. Tsallis with `q != 1` is
//!   base-independent: `base` is ignored (and not validated), and the natural
//!   value `(I_q - 1) / (1 - q)` is returned.
//!
//! Invalid-sample edge behavior is intentionally stricter than the const
//! wrappers: empty data, mismatched rows, `k >= N` self-queries, `k > len(Q)`
//! cross queries and non-finite input are rejected up front with structured
//! [`ExpfamError`] values, whereas some const/Python paths return `NaN`/`+inf`
//! or panic. Valid inputs retain the exact core/Python local conventions.
//!
//! Local values are returned in input row order for KL entropy and KSG
//! MI/CMI (and in embedded base-index order of length `S` for KSG TE/CTE).
//! Their global value is the mean of the local values. Rényi and Tsallis are
//! global-only, and cross-entropy never returns locals. Requesting unsupported
//! locals returns [`ExpfamError::LocalValuesUnsupported`].
//!
//! ## Noise policy
//!
//! Every runtime measure family takes a [`NoiseConfig`] with a non-negative
//! finite level and an optional scalar seed (default level `0.0`, seed
//! `None`). When the level is zero or negative zero (including when Python
//! pre-generates noise), no native noise is added and no RNG is initialized.
//! When the level is positive, Gaussian noise is added once per input
//! coordinate at measure entry — before concatenation/embedding and before any
//! neighbor search — using a deterministic native RNG seeded from the optional
//! scalar seed. A seeded call is reproducible bit-for-bit. Without a seed a
//! fresh system RNG is used. Native RNG sequences are not expected to match
//! NumPy bit-for-bit.
//!
//! Noise ordering matches the Python calculation order. Multi-block inputs are
//! processed in block order and row-major within each block, where a Python
//! top-level array is passed by bindings as one block. MI and CMI apply one
//! noise stage to all data variable blocks in order and then all condition
//! blocks in order before any entropy space is built. Entropy and
//! joint-entropy apply one stage to the variable blocks in order.
//! Cross-entropy uses one RNG stage for the query P blocks in order and then
//! the reference Q blocks in order. TE and CTE apply one stage to the source
//! blocks, then destination blocks, then condition blocks before embedding, so
//! overlapping histories reuse the same noisy raw time samples. Internal
//! entropy sub-estimates and embedded CMI calls use clean zero-noise configs
//! and the const engines are built with zero noise internally so noise is
//! never applied twice. The default zero noise leaves every measure bitwise
//! identical to its previous no-noise path. Statistical parity remains
//! Python-owned.
//!
//! ## Validation and errors
//!
//! Runtime entry points validate configuration, worker policy, block counts,
//! row/column shapes, finite values, dimensions (`1..=32` per density space),
//! sample bounds for `k`, base scaling, parameter domains, noise and metric
//! selection up front, and return structured [`ExpfamError`] values. Invalid
//! user input never panics or asserts. Constant/duplicate data is valid and
//! follows the core zero-distance semantics; `N = 1` self-queries fail with
//! [`ExpfamError::InsufficientSelfSamples`] because no neighbor exists.
//!
//! ## Worker policy and GPU eligibility
//!
//! `force_cpu` is propagated to every estimator in a density space (and to
//! both P and Q in cross-entropy and to every entropy sub-estimator of
//! Rényi/Tsallis MI/CMI/TE/CTE), preserving the existing GPU size/dimension
//! gates and metric eligibility (`p = 2` or `+inf` only). The KSG
//! MI/CMI/TE/CTE core path has no dense GPU tier (matching the const-generic
//! KSG estimators), so `force_cpu` is accepted for interface consistency and
//! does not change those results. [`WorkerPolicy`] mirrors the kernel runtime
//! API: `Default` uses the global environment, `Serial` installs a cached
//! single-thread scoped pool, and `Threads(n)` installs a cached `n`-thread
//! scoped pool. Feature-off builds run serially. KSG MI/CMI/TE/CTE use the same
//! query-parallel joint-radius and marginal-counting loops as the const-generic
//! KSG paths when `parallel` is enabled. The KL/Rényi/Tsallis entropy/cross
//! paths (and Rényi/Tsallis MI/CMI/TE/CTE entropy sub-estimators) still
//! execute their kNN queries serially.
//!
//! TE/CTE embedding and KSG/Rényi/Tsallis TE/CTE entry points build on the
//! same shared column-plan, validation, worker and error types. Embedding
//! materialises the oldest-first history/future arrays before the embedded
//! spaces use the same generalized KSG CMI or Rényi/Tsallis CMI engines.
//!
//! Performance note: CMI currently evaluates its entropy spaces / marginal
//! counting passes separately (Rényi/Tsallis per-variable, joint and condition
//! entropy sub-estimates, KSG three marginal count passes). A fused
//! single-pass CMI implementation is a future performance follow-up that would
//! not change this API or its values.

use super::kozachenko_leonenko::KozachenkoLeonenkoEntropy;
use super::ksg::SortedSpace;
use super::renyi::RenyiEntropy;
use super::tsallis::TsallisEntropy;
use super::utils::{KsgType, kth_neighbor_radii_points};
use crate::estimators::approaches::common_nd::dataset::NdDataset;
use crate::estimators::approaches::common_nd::metric::MinkowskiP;
#[cfg(feature = "parallel")]
use crate::estimators::parallel::{PARALLEL_MIN_QUERIES, chunked_map};
use crate::estimators::traits::{CrossEntropy, GlobalValue, LocalValues};
use core::fmt;
use ndarray::{Array1, Array2, ArrayView2};
use rand::rngs::SmallRng;
use rand::{SeedableRng, thread_rng};
use rand_distr::{Distribution, Normal};
use statrs::function::gamma::digamma;
use std::any::Any;

/// Maximum runtime density-space dimension supported by the shared const-K
/// dispatcher.
pub const MAX_DIMENSION: usize = 32;

/// Requested output shape for runtime measures (entropy, cross-entropy,
/// mutual/conditional mutual information and transfer/conditional transfer
/// entropy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputRequest {
    /// Compute only the global value; do not allocate a local result array.
    GlobalOnly,
    /// Compute and return both local values (row order) and their global mean.
    LocalAndGlobal,
}

/// CPU worker policy for runtime expfam calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerPolicy {
    /// Use the caller/global Rayon pool when `parallel` is enabled, otherwise
    /// the serial CPU path.
    Default,
    /// Explicit `workers = 1`: force serial CPU evaluation even when the global
    /// pool has multiple threads.
    Serial,
    /// Scoped pool with `n >= 1` threads (`Threads(1)` behaves like `Serial`).
    Threads(usize),
}

impl WorkerPolicy {
    /// Map an optional requested worker count to a policy: `None` -> `Default`,
    /// `Some(1)` -> `Serial`, `Some(n > 1)` -> `Threads(n)`.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidWorkers`] for `Some(0)`.
    pub fn from_requested(workers: Option<usize>) -> Result<Self, ExpfamError> {
        match workers {
            None => Ok(Self::Default),
            Some(0) => Err(ExpfamError::InvalidWorkers { workers: 0 }),
            Some(1) => Ok(Self::Serial),
            Some(n) => Ok(Self::Threads(n)),
        }
    }

    /// Validate the policy (`Threads(0)` is rejected).
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidWorkers`] for zero worker counts.
    pub fn validate(self) -> Result<(), ExpfamError> {
        if let Self::Threads(0) = self {
            return Err(ExpfamError::InvalidWorkers { workers: 0 });
        }
        Ok(())
    }
}

/// Structured errors returned by the fallible runtime expfam API.
///
/// No user-supplied input, configuration or worker policy should panic through
/// the runtime entry points; invalid states are reported through this type.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ExpfamError {
    /// The input has no samples (zero rows).
    EmptyData,
    /// One input block has zero columns.
    EmptyColumns {
        /// Index of the offending block within its group.
        block: usize,
    },
    /// A variable group supplied fewer blocks than required.
    TooFewVariables {
        /// Minimum number of blocks required.
        minimum: usize,
        /// Number of blocks actually supplied.
        actual: usize,
    },
    /// A fixed-variable measure supplied more blocks than it accepts.
    TooManyVariables {
        /// Maximum number of blocks accepted.
        maximum: usize,
        /// Number of blocks actually supplied.
        actual: usize,
    },
    /// A conditional mutual information call supplied no condition blocks.
    TooFewConditionBlocks {
        /// Minimum number of condition blocks required.
        minimum: usize,
        /// Number of condition blocks actually supplied.
        actual: usize,
    },
    /// Input blocks in one density space have mismatched sample counts.
    RowCountMismatch {
        /// Row count of the first block.
        expected: usize,
        /// Row count of the mismatching block.
        actual: usize,
    },
    /// Cross-entropy P and Q spaces have different total column counts.
    DimensionMismatch {
        /// Expected total dimension (reference Q).
        expected: usize,
        /// Actual total dimension (query P).
        actual: usize,
    },
    /// A density space has more than [`MAX_DIMENSION`] total columns.
    UnsupportedDimension {
        /// Total number of columns in the rejected density space.
        dimension: usize,
    },
    /// Dimension arithmetic overflowed `usize`.
    DimensionOverflow,
    /// A data value is NaN or infinite.
    NonFiniteInput {
        /// Row index of the offending value.
        row: usize,
        /// Column index of the offending value in its block group.
        column: usize,
    },
    /// Internal column-plan indexing fell outside validated bounds.
    IndexOutOfBounds {
        /// Offending row index.
        row: usize,
        /// Offending column index.
        column: usize,
    },
    /// `k` must be a positive integer.
    InvalidK {
        /// Rejected `k`.
        k: usize,
    },
    /// A self-query entropy needs at least `k + 1` samples (`k < N`).
    InsufficientSelfSamples {
        /// Requested neighbor order.
        k: usize,
        /// Available samples.
        n_samples: usize,
    },
    /// A cross-entropy reference cloud needs at least `k` samples (`k <= M`).
    InsufficientReferenceSamples {
        /// Requested neighbor order.
        k: usize,
        /// Available reference samples.
        n_samples: usize,
    },
    /// Rényi `alpha` must be finite and strictly positive.
    InvalidAlpha {
        /// Rejected `alpha`.
        alpha: f64,
    },
    /// Tsallis `q` must be finite and strictly positive.
    InvalidQ {
        /// Rejected `q`.
        q: f64,
    },
    /// A logarithm base must be finite, positive and not `1`.
    InvalidBase {
        /// Rejected base.
        base: f64,
    },
    /// Native noise level must be finite and non-negative.
    InvalidNoise {
        /// Rejected noise level.
        noise_level: f64,
    },
    /// Minkowski `p` must be finite and `>= 1`, or `+inf`.
    InvalidMetric {
        /// Rejected Minkowski power.
        p: f64,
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
    /// Initializing the optional native system RNG failed.
    RandomSourceFailed {
        /// Underlying RNG failure detail.
        detail: String,
    },
    /// Local values were requested for a measure that does not support them.
    LocalValuesUnsupported {
        /// Human-readable measure name.
        measure: &'static str,
    },
    /// A history length must be at least 1.
    InvalidHistory {
        /// Name of the offending history field.
        field: &'static str,
        /// Rejected length.
        length: usize,
    },
    /// An embedding step size must be at least 1.
    InvalidStepSize {
        /// Rejected step size.
        step_size: usize,
    },
    /// The requested embedding's maximum delay is not smaller than the data
    /// length, yielding no valid observation rows.
    MaxDelayExceedsData {
        /// `max(histories) * step_size`.
        max_delay: usize,
        /// Available input rows.
        n_samples: usize,
    },
    /// A runtime configuration combination is invalid.
    InvalidConfig {
        /// Description of the invalid combination.
        detail: String,
    },
}

impl fmt::Display for ExpfamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyData => write!(f, "expfam runtime requires non-empty data"),
            Self::EmptyColumns { block } => {
                write!(f, "expfam input block {block} has zero columns")
            }
            Self::TooFewVariables { minimum, actual } => write!(
                f,
                "expfam runtime requires at least {minimum} variable block(s), got {actual}"
            ),
            Self::TooManyVariables { maximum, actual } => write!(
                f,
                "expfam runtime accepts at most {maximum} variable block(s), got {actual}"
            ),
            Self::TooFewConditionBlocks { minimum, actual } => write!(
                f,
                "expfam runtime requires at least {minimum} condition block(s), got {actual}"
            ),
            Self::RowCountMismatch { expected, actual } => write!(
                f,
                "input row counts must match: expected {expected}, got {actual}"
            ),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "expected {expected} dimensions, got {actual} columns")
            }
            Self::UnsupportedDimension { dimension } => write!(
                f,
                "expfam runtime API supports 1..={MAX_DIMENSION} dimensions per space, got {dimension}"
            ),
            Self::DimensionOverflow => write!(f, "dimension arithmetic overflowed"),
            Self::NonFiniteInput { row, column } => {
                write!(f, "non-finite input value at row {row}, column {column}")
            }
            Self::IndexOutOfBounds { row, column } => {
                write!(
                    f,
                    "expfam column plan index ({row}, {column}) is out of bounds"
                )
            }
            Self::InvalidK { k } => write!(f, "k must be at least 1, got {k}"),
            Self::InsufficientSelfSamples { k, n_samples } => write!(
                f,
                "self-query requires k < n_samples (k={k}, n_samples={n_samples})"
            ),
            Self::InsufficientReferenceSamples { k, n_samples } => write!(
                f,
                "cross-entropy requires k <= reference samples (k={k}, n_samples={n_samples})"
            ),
            Self::InvalidAlpha { alpha } => {
                write!(f, "Renyi alpha must be finite and positive, got {alpha}")
            }
            Self::InvalidQ { q } => {
                write!(f, "Tsallis q must be finite and positive, got {q}")
            }
            Self::InvalidBase { base } => write!(
                f,
                "logarithm base must be finite, positive and not 1, got {base}"
            ),
            Self::InvalidNoise { noise_level } => write!(
                f,
                "noise level must be finite and non-negative, got {noise_level}"
            ),
            Self::InvalidMetric { p } => {
                write!(f, "Minkowski p must be finite and >= 1, or +inf, got {p}")
            }
            Self::InvalidWorkers { workers } => {
                write!(f, "expfam worker count must be at least 1, got {workers}")
            }
            Self::WorkerPoolFailed { workers, detail } => write!(
                f,
                "failed to create scoped worker pool with {workers} workers: {detail}"
            ),
            Self::RandomSourceFailed { detail } => {
                write!(f, "failed to initialize native random source: {detail}")
            }
            Self::LocalValuesUnsupported { measure } => {
                write!(f, "local values are not supported for {measure}")
            }
            Self::InvalidHistory { field, length } => {
                write!(f, "{field} must be at least 1, got {length}")
            }
            Self::InvalidStepSize { step_size } => {
                write!(f, "step_size must be at least 1, got {step_size}")
            }
            Self::MaxDelayExceedsData {
                max_delay,
                n_samples,
            } => write!(
                f,
                "embedding max_delay {max_delay} must be smaller than the number of input rows {n_samples}"
            ),
            Self::InvalidConfig { detail } => {
                write!(f, "invalid expfam runtime configuration: {detail}")
            }
        }
    }
}

impl std::error::Error for ExpfamError {}

/// Native Gaussian noise configuration for KL, KSG, Rényi and Tsallis runtime
/// measures.
///
/// `level == 0.0` (including negative zero) disables native noise entirely and
/// does not initialize an RNG, regardless of `seed` (the default). A positive
/// finite level adds Gaussian noise with standard deviation `level` once per
/// input coordinate at measure entry, using a deterministic native RNG seeded
/// from `seed` when provided. When Python has already pre-generated noise, use
/// `level == 0.0` so noise is never added twice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseConfig {
    /// Gaussian noise standard deviation (`>= 0`, finite).
    pub level: f64,
    /// Optional scalar seed for deterministic native noise.
    pub seed: Option<u64>,
}

impl Default for NoiseConfig {
    fn default() -> Self {
        Self {
            level: 0.0,
            seed: None,
        }
    }
}

impl NoiseConfig {
    /// Zero noise (no native RNG is initialized).
    pub const fn none() -> Self {
        Self {
            level: 0.0,
            seed: None,
        }
    }

    /// Create a validated noise configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidNoise`] unless `level` is finite and
    /// non-negative.
    pub fn new(level: f64, seed: Option<u64>) -> Result<Self, ExpfamError> {
        let config = Self { level, seed };
        config.validate()?;
        Ok(config)
    }

    /// Create a seeded noise configuration.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn seeded(level: f64, seed: u64) -> Result<Self, ExpfamError> {
        Self::new(level, Some(seed))
    }

    /// Validate the noise level.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidNoise`] unless `level` is finite and
    /// non-negative.
    pub fn validate(&self) -> Result<(), ExpfamError> {
        if self.level.is_finite() && self.level >= 0.0 {
            Ok(())
        } else {
            Err(ExpfamError::InvalidNoise {
                noise_level: self.level,
            })
        }
    }
}

/// Validated configuration for KSG MI/CMI/TE/CTE runtime measures.
///
/// Shared by [`ksg_mi`], [`ksg_cmi`], [`ksg_te`] and [`ksg_cte`]. The
/// measure-specific aliases ([`KsgMiConfig`], [`KsgCmiConfig`],
/// [`KsgTeConfig`], [`KsgCteConfig`]) name the same type.
#[derive(Clone, Debug, PartialEq)]
pub struct KsgConfig {
    /// Neighbor order (`>= 1`; self-queries require `k < N`).
    pub k: usize,
    /// KSG type (Type I strict or Type II inclusive marginal counting).
    pub ksg_type: KsgType,
    /// Logarithm base (default `e`); must be finite, positive and not `1`.
    pub base: f64,
    /// Minkowski metric (default `+inf` / Chebyshev, matching the core KSG
    /// estimator).
    pub metric: MinkowskiP,
    /// Native noise configuration (default zero).
    pub noise: NoiseConfig,
    /// Bypass any GPU kNN tier. KSG MI/CMI/TE/CTE currently have no GPU tier,
    /// so this is accepted for interface consistency and propagation.
    pub force_cpu: bool,
    /// Source history length for TE/CTE (`>= 1` when used, default `1`,
    /// ignored by MI/CMI).
    pub src_hist_len: usize,
    /// Destination history length for TE/CTE (`>= 1` when used, default `1`,
    /// ignored by MI/CMI).
    pub dest_hist_len: usize,
    /// Conditioning history length for CTE (`>= 1` when used, default `1`,
    /// ignored by TE and MI/CMI).
    pub cond_hist_len: usize,
    /// Embedding step size for TE/CTE (`>= 1` when used, default `1`,
    /// ignored by MI/CMI).
    pub step_size: usize,
}

impl KsgConfig {
    /// Create a validated KSG configuration with core defaults (`Type1`,
    /// natural log, Chebyshev metric, zero noise, unit histories/step).
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidK`] if `k == 0`.
    pub fn new(k: usize) -> Result<Self, ExpfamError> {
        let config = Self {
            k,
            ksg_type: KsgType::Type1,
            base: std::f64::consts::E,
            metric: MinkowskiP::INF,
            noise: NoiseConfig::none(),
            force_cpu: false,
            src_hist_len: 1,
            dest_hist_len: 1,
            cond_hist_len: 1,
            step_size: 1,
        };
        config.validate()?;
        Ok(config)
    }

    /// Select the KSG type (Type1/Type2).
    pub fn with_type(mut self, ksg_type: KsgType) -> Self {
        self.ksg_type = ksg_type;
        self
    }

    /// Set the logarithm base and validate it.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidBase`] unless the base is finite, positive
    /// and not `1`.
    pub fn with_base(mut self, base: f64) -> Result<Self, ExpfamError> {
        self.base = base;
        self.validate()?;
        Ok(self)
    }

    /// Select a validated metric, canonicalized and validated before use.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidMetric`] for corrupted internal metric
    /// states (`NaN`, values below `1`, or `-inf`); `+inf` is canonicalized to
    /// [`MinkowskiP::INF`].
    pub fn with_metric(mut self, metric: MinkowskiP) -> Result<Self, ExpfamError> {
        self.metric = validate_metric(metric)?;
        Ok(self)
    }

    /// Select the Minkowski power `p >= 1` (finite or `+inf`).
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidMetric`] for `NaN`, values below `1`, or
    /// `-inf`.
    pub fn with_minkowski_p(mut self, p: f64) -> Result<Self, ExpfamError> {
        let metric = MinkowskiP::try_new(p).map_err(|_| ExpfamError::InvalidMetric { p })?;
        self.metric = metric;
        Ok(self)
    }

    /// Set native noise level and optional scalar seed.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidNoise`] for negative or non-finite levels.
    pub fn with_noise(mut self, level: f64, seed: Option<u64>) -> Result<Self, ExpfamError> {
        self.noise = NoiseConfig::new(level, seed)?;
        Ok(self)
    }

    /// Set the native noise configuration directly.
    ///
    /// # Errors
    ///
    /// Validates the supplied noise configuration.
    pub fn with_noise_config(mut self, noise: NoiseConfig) -> Result<Self, ExpfamError> {
        noise.validate()?;
        self.noise = noise;
        Ok(self)
    }

    /// Set whether to bypass any GPU kNN tier.
    pub fn with_force_cpu(mut self, force_cpu: bool) -> Self {
        self.force_cpu = force_cpu;
        self
    }

    /// Set runtime TE/CTE embedding parameters (histories and step size).
    ///
    /// Embedding values are validated by the TE/CTE entry points according to
    /// the fields each measure uses: TE ignores `cond_hist_len`, CTE validates
    /// all histories and `step_size`, and MI/CMI ignore all embedding fields.
    /// This builder only re-validates the existing core configuration fields.
    ///
    /// # Errors
    ///
    /// Returns a structured error if the existing core configuration is
    /// invalid (for example `k`, `alpha`/`q` when present, `base`, metric or
    /// noise where applicable, with `base` ignored for Tsallis `q != 1`).
    pub fn with_embedding(
        mut self,
        src_hist_len: usize,
        dest_hist_len: usize,
        cond_hist_len: usize,
        step_size: usize,
    ) -> Result<Self, ExpfamError> {
        self.src_hist_len = src_hist_len;
        self.dest_hist_len = dest_hist_len;
        self.cond_hist_len = cond_hist_len;
        self.step_size = step_size;
        self.validate()?;
        Ok(self)
    }

    /// Validate the core configuration fields (embedding fields are validated
    /// by the TE/CTE entry points and ignored by MI/CMI).
    ///
    /// # Errors
    ///
    /// Returns a structured error for invalid `k`, base, metric or noise.
    pub fn validate(&self) -> Result<(), ExpfamError> {
        validate_k(self.k)?;
        validate_base(self.base)?;
        validate_metric(self.metric)?;
        self.noise.validate()?;
        Ok(())
    }
}

/// Alias for the KSG mutual information configuration ([`KsgConfig`]).
pub type KsgMiConfig = KsgConfig;

/// Alias for the KSG conditional mutual information configuration
/// ([`KsgConfig`]).
pub type KsgCmiConfig = KsgConfig;

/// Alias for the KSG transfer entropy configuration ([`KsgConfig`]).
pub type KsgTeConfig = KsgConfig;

/// Alias for the KSG conditional transfer entropy configuration
/// ([`KsgConfig`]).
pub type KsgCteConfig = KsgConfig;

/// Validated configuration for Kozachenko-Leonenko runtime measures.
#[derive(Clone, Debug, PartialEq)]
pub struct KlConfig {
    /// Neighbor order (`>= 1`; self-queries require `k < N`, cross `k <= M`).
    pub k: usize,
    /// KSG type used by the shared KL formulas.
    pub ksg_type: KsgType,
    /// Logarithm base (default `e`); must be finite, positive and not `1`.
    pub base: f64,
    /// Minkowski metric (default `+inf` / Chebyshev, matching the core KL
    /// estimator).
    pub metric: MinkowskiP,
    /// Native noise configuration (default zero).
    pub noise: NoiseConfig,
    /// Bypass the GPU kNN tier even when the `gpu` feature is enabled.
    pub force_cpu: bool,
}

impl KlConfig {
    /// Create a validated KL configuration with core defaults (`Type1`,
    /// natural log, Chebyshev metric, zero noise, GPU eligible).
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidK`] if `k == 0`.
    pub fn new(k: usize) -> Result<Self, ExpfamError> {
        let config = Self {
            k,
            ksg_type: KsgType::Type1,
            base: std::f64::consts::E,
            metric: MinkowskiP::INF,
            noise: NoiseConfig::none(),
            force_cpu: false,
        };
        config.validate()?;
        Ok(config)
    }

    /// Select the KL KSG type (Type1/Type2).
    pub fn with_type(mut self, ksg_type: KsgType) -> Self {
        self.ksg_type = ksg_type;
        self
    }

    /// Set the logarithm base and validate it.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidBase`] unless the base is finite, positive
    /// and not `1`.
    pub fn with_base(mut self, base: f64) -> Result<Self, ExpfamError> {
        self.base = base;
        self.validate()?;
        Ok(self)
    }

    /// Select a validated metric, canonicalized and validated before use.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidMetric`] for corrupted internal metric
    /// states (`NaN`, values below `1`, or `-inf`); `+inf` is canonicalized to
    /// [`MinkowskiP::INF`].
    pub fn with_metric(mut self, metric: MinkowskiP) -> Result<Self, ExpfamError> {
        self.metric = validate_metric(metric)?;
        Ok(self)
    }

    /// Select the Minkowski power `p >= 1` (finite or `+inf`).
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidMetric`] for `NaN`, values below `1`, or
    /// `-inf`.
    pub fn with_minkowski_p(mut self, p: f64) -> Result<Self, ExpfamError> {
        let metric = MinkowskiP::try_new(p).map_err(|_| ExpfamError::InvalidMetric { p })?;
        self.metric = metric;
        Ok(self)
    }

    /// Set native noise level and optional scalar seed.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidNoise`] for negative or non-finite levels.
    pub fn with_noise(mut self, level: f64, seed: Option<u64>) -> Result<Self, ExpfamError> {
        self.noise = NoiseConfig::new(level, seed)?;
        Ok(self)
    }

    /// Set the native noise configuration directly.
    ///
    /// # Errors
    ///
    /// Validates the supplied noise configuration.
    pub fn with_noise_config(mut self, noise: NoiseConfig) -> Result<Self, ExpfamError> {
        noise.validate()?;
        self.noise = noise;
        Ok(self)
    }

    /// Set whether to bypass the GPU kNN tier.
    pub fn with_force_cpu(mut self, force_cpu: bool) -> Self {
        self.force_cpu = force_cpu;
        self
    }

    /// Validate all configuration fields.
    ///
    /// # Errors
    ///
    /// Returns a structured error for invalid `k`, base, metric or noise.
    pub fn validate(&self) -> Result<(), ExpfamError> {
        validate_k(self.k)?;
        validate_base(self.base)?;
        validate_metric(self.metric)?;
        self.noise.validate()?;
        Ok(())
    }
}

/// Validated configuration for Rényi runtime measures.
///
/// Shared by entropy/cross-entropy, MI/CMI and TE/CTE entry points. The
/// measure-specific aliases ([`RenyiMiConfig`], [`RenyiCmiConfig`],
/// [`RenyiTeConfig`], [`RenyiCteConfig`]) name the same type.
#[derive(Clone, Debug, PartialEq)]
pub struct RenyiConfig {
    /// Neighbor order (`>= 1`).
    pub k: usize,
    /// Rényi order `alpha` (finite, positive; exact `1.0` is the Shannon branch).
    pub alpha: f64,
    /// Logarithm base (default `e`); must be finite, positive and not `1`.
    pub base: f64,
    /// Minkowski metric (default Euclidean, matching the core Rényi estimator).
    pub metric: MinkowskiP,
    /// Native noise configuration (default zero).
    pub noise: NoiseConfig,
    /// Bypass the GPU kNN tier even when the `gpu` feature is enabled.
    pub force_cpu: bool,
    /// Source history length for TE/CTE (`>= 1` when used, default `1`,
    /// ignored by MI/CMI).
    pub src_hist_len: usize,
    /// Destination history length for TE/CTE (`>= 1` when used, default `1`,
    /// ignored by MI/CMI).
    pub dest_hist_len: usize,
    /// Conditioning history length for CTE (`>= 1` when used, default `1`,
    /// ignored by TE and MI/CMI).
    pub cond_hist_len: usize,
    /// Embedding step size for TE/CTE (`>= 1` when used, default `1`,
    /// ignored by MI/CMI).
    pub step_size: usize,
}

impl RenyiConfig {
    /// Create a validated Rényi configuration with core defaults (natural log,
    /// Euclidean metric, zero noise, GPU eligible, unit histories/step).
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidK`] or [`ExpfamError::InvalidAlpha`] for
    /// `k == 0` or a non-finite/non-positive `alpha`.
    pub fn new(k: usize, alpha: f64) -> Result<Self, ExpfamError> {
        let config = Self {
            k,
            alpha,
            base: std::f64::consts::E,
            metric: MinkowskiP::TWO,
            noise: NoiseConfig::none(),
            force_cpu: false,
            src_hist_len: 1,
            dest_hist_len: 1,
            cond_hist_len: 1,
            step_size: 1,
        };
        config.validate()?;
        Ok(config)
    }

    /// Set the logarithm base and validate it.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidBase`] unless the base is finite, positive
    /// and not `1`.
    pub fn with_base(mut self, base: f64) -> Result<Self, ExpfamError> {
        self.base = base;
        self.validate()?;
        Ok(self)
    }

    /// Select a validated metric, canonicalized and validated before use.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidMetric`] for corrupted internal metric
    /// states (`NaN`, values below `1`, or `-inf`); `+inf` is canonicalized to
    /// [`MinkowskiP::INF`].
    pub fn with_metric(mut self, metric: MinkowskiP) -> Result<Self, ExpfamError> {
        self.metric = validate_metric(metric)?;
        Ok(self)
    }

    /// Select the Minkowski power `p >= 1` (finite or `+inf`).
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidMetric`] for `NaN`, values below `1`, or
    /// `-inf`.
    pub fn with_minkowski_p(mut self, p: f64) -> Result<Self, ExpfamError> {
        let metric = MinkowskiP::try_new(p).map_err(|_| ExpfamError::InvalidMetric { p })?;
        self.metric = metric;
        Ok(self)
    }

    /// Set native noise level and optional scalar seed.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidNoise`] for negative or non-finite levels.
    pub fn with_noise(mut self, level: f64, seed: Option<u64>) -> Result<Self, ExpfamError> {
        self.noise = NoiseConfig::new(level, seed)?;
        Ok(self)
    }

    /// Set the native noise configuration directly.
    ///
    /// # Errors
    ///
    /// Validates the supplied noise configuration.
    pub fn with_noise_config(mut self, noise: NoiseConfig) -> Result<Self, ExpfamError> {
        noise.validate()?;
        self.noise = noise;
        Ok(self)
    }

    /// Set whether to bypass the GPU kNN tier.
    pub fn with_force_cpu(mut self, force_cpu: bool) -> Self {
        self.force_cpu = force_cpu;
        self
    }

    /// Set runtime TE/CTE embedding parameters (histories and step size).
    ///
    /// Embedding values are validated by the TE/CTE entry points according to
    /// the fields each measure uses: TE ignores `cond_hist_len`, CTE validates
    /// all histories and `step_size`, and MI/CMI ignore all embedding fields.
    /// This builder only re-validates the existing core configuration fields.
    ///
    /// # Errors
    ///
    /// Returns a structured error if the existing core configuration is
    /// invalid (for example `k`, `alpha`/`q` when present, `base`, metric or
    /// noise where applicable, with `base` ignored for Tsallis `q != 1`).
    pub fn with_embedding(
        mut self,
        src_hist_len: usize,
        dest_hist_len: usize,
        cond_hist_len: usize,
        step_size: usize,
    ) -> Result<Self, ExpfamError> {
        self.src_hist_len = src_hist_len;
        self.dest_hist_len = dest_hist_len;
        self.cond_hist_len = cond_hist_len;
        self.step_size = step_size;
        self.validate()?;
        Ok(self)
    }

    /// Validate the core configuration fields (embedding fields are validated
    /// by the TE/CTE entry points and ignored by MI/CMI).
    ///
    /// # Errors
    ///
    /// Returns a structured error for invalid `k`, `alpha`, base, metric or
    /// noise.
    pub fn validate(&self) -> Result<(), ExpfamError> {
        validate_k(self.k)?;
        validate_alpha(self.alpha)?;
        validate_base(self.base)?;
        validate_metric(self.metric)?;
        self.noise.validate()?;
        Ok(())
    }
}

/// Alias for the Rényi mutual information configuration ([`RenyiConfig`]).
pub type RenyiMiConfig = RenyiConfig;

/// Alias for the Rényi conditional mutual information configuration
/// ([`RenyiConfig`]).
pub type RenyiCmiConfig = RenyiConfig;

/// Alias for the Rényi transfer entropy configuration ([`RenyiConfig`]).
pub type RenyiTeConfig = RenyiConfig;

/// Alias for the Rényi conditional transfer entropy configuration
/// ([`RenyiConfig`]).
pub type RenyiCteConfig = RenyiConfig;

/// Validated configuration for Tsallis runtime measures.
///
/// Shared by entropy/cross-entropy, MI/CMI and TE/CTE entry points. The
/// measure-specific aliases ([`TsallisMiConfig`], [`TsallisCmiConfig`],
/// [`TsallisTeConfig`], [`TsallisCteConfig`]) name the same type. For `q != 1`,
/// `base` is ignored and not validated (matching the core/Python
/// branch rule). For `q == 1`, the Shannon branch uses `ln(base)` and requires
/// a finite, positive base different from `1`.
#[derive(Clone, Debug, PartialEq)]
pub struct TsallisConfig {
    /// Neighbor order (`>= 1`).
    pub k: usize,
    /// Entropic index `q` (finite, positive; exact `1.0` is the Shannon branch).
    pub q: f64,
    /// Logarithm base (default `e`); used and validated only for `q == 1.0`.
    pub base: f64,
    /// Minkowski metric (default Euclidean, matching the core Tsallis estimator).
    pub metric: MinkowskiP,
    /// Native noise configuration (default zero).
    pub noise: NoiseConfig,
    /// Bypass the GPU kNN tier even when the `gpu` feature is enabled.
    pub force_cpu: bool,
    /// Source history length for TE/CTE (`>= 1` when used, default `1`,
    /// ignored by MI/CMI).
    pub src_hist_len: usize,
    /// Destination history length for TE/CTE (`>= 1` when used, default `1`,
    /// ignored by MI/CMI).
    pub dest_hist_len: usize,
    /// Conditioning history length for CTE (`>= 1` when used, default `1`,
    /// ignored by TE and MI/CMI).
    pub cond_hist_len: usize,
    /// Embedding step size for TE/CTE (`>= 1` when used, default `1`,
    /// ignored by MI/CMI).
    pub step_size: usize,
}

impl TsallisConfig {
    /// Create a validated Tsallis configuration with core defaults (natural
    /// log, Euclidean metric, zero noise, GPU eligible, unit histories/step).
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidK`] or [`ExpfamError::InvalidQ`] for
    /// `k == 0` or a non-finite/non-positive `q`.
    pub fn new(k: usize, q: f64) -> Result<Self, ExpfamError> {
        let config = Self {
            k,
            q,
            base: std::f64::consts::E,
            metric: MinkowskiP::TWO,
            noise: NoiseConfig::none(),
            force_cpu: false,
            src_hist_len: 1,
            dest_hist_len: 1,
            cond_hist_len: 1,
            step_size: 1,
        };
        config.validate()?;
        Ok(config)
    }

    /// Set the logarithm base and validate it when `q == 1.0`.
    ///
    /// For `q != 1.0` the base is ignored, matching the core/Python contract;
    /// an unsupported base is accepted and has no effect.
    ///
    /// # Errors
    ///
    /// For `q == 1.0`, returns [`ExpfamError::InvalidBase`] unless the base is
    /// finite, positive and not `1`.
    pub fn with_base(mut self, base: f64) -> Result<Self, ExpfamError> {
        self.base = base;
        self.validate()?;
        Ok(self)
    }

    /// Select a validated metric, canonicalized and validated before use.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidMetric`] for corrupted internal metric
    /// states (`NaN`, values below `1`, or `-inf`); `+inf` is canonicalized to
    /// [`MinkowskiP::INF`].
    pub fn with_metric(mut self, metric: MinkowskiP) -> Result<Self, ExpfamError> {
        self.metric = validate_metric(metric)?;
        Ok(self)
    }

    /// Select the Minkowski power `p >= 1` (finite or `+inf`).
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidMetric`] for `NaN`, values below `1`, or
    /// `-inf`.
    pub fn with_minkowski_p(mut self, p: f64) -> Result<Self, ExpfamError> {
        let metric = MinkowskiP::try_new(p).map_err(|_| ExpfamError::InvalidMetric { p })?;
        self.metric = metric;
        Ok(self)
    }

    /// Set native noise level and optional scalar seed.
    ///
    /// # Errors
    ///
    /// Returns [`ExpfamError::InvalidNoise`] for negative or non-finite levels.
    pub fn with_noise(mut self, level: f64, seed: Option<u64>) -> Result<Self, ExpfamError> {
        self.noise = NoiseConfig::new(level, seed)?;
        Ok(self)
    }

    /// Set the native noise configuration directly.
    ///
    /// # Errors
    ///
    /// Validates the supplied noise configuration.
    pub fn with_noise_config(mut self, noise: NoiseConfig) -> Result<Self, ExpfamError> {
        noise.validate()?;
        self.noise = noise;
        Ok(self)
    }

    /// Set whether to bypass the GPU kNN tier.
    pub fn with_force_cpu(mut self, force_cpu: bool) -> Self {
        self.force_cpu = force_cpu;
        self
    }

    /// Set runtime TE/CTE embedding parameters (histories and step size).
    ///
    /// Embedding values are validated by the TE/CTE entry points according to
    /// the fields each measure uses: TE ignores `cond_hist_len`, CTE validates
    /// all histories and `step_size`, and MI/CMI ignore all embedding fields.
    /// This builder only re-validates the existing core configuration fields.
    ///
    /// # Errors
    ///
    /// Returns a structured error if the existing core configuration is
    /// invalid (for example `k`, `alpha`/`q` when present, `base`, metric or
    /// noise where applicable, with `base` ignored for Tsallis `q != 1`).
    pub fn with_embedding(
        mut self,
        src_hist_len: usize,
        dest_hist_len: usize,
        cond_hist_len: usize,
        step_size: usize,
    ) -> Result<Self, ExpfamError> {
        self.src_hist_len = src_hist_len;
        self.dest_hist_len = dest_hist_len;
        self.cond_hist_len = cond_hist_len;
        self.step_size = step_size;
        self.validate()?;
        Ok(self)
    }

    /// Validate the core configuration fields, with branch-dependent base
    /// checking (embedding fields are validated by the TE/CTE entry points and
    /// ignored by MI/CMI). Noise is validated for every `q`, independent of
    /// the base branch.
    ///
    /// # Errors
    ///
    /// Returns a structured error for invalid `k`, `q`, metric, noise, or
    /// (only when `q == 1.0`) base.
    pub fn validate(&self) -> Result<(), ExpfamError> {
        validate_k(self.k)?;
        validate_q(self.q)?;
        if self.q == 1.0 {
            validate_base(self.base)?;
        }
        validate_metric(self.metric)?;
        self.noise.validate()?;
        Ok(())
    }
}

/// Alias for the Tsallis mutual information configuration ([`TsallisConfig`]).
pub type TsallisMiConfig = TsallisConfig;

/// Alias for the Tsallis conditional mutual information configuration
/// ([`TsallisConfig`]).
pub type TsallisCmiConfig = TsallisConfig;

/// Alias for the Tsallis transfer entropy configuration ([`TsallisConfig`]).
pub type TsallisTeConfig = TsallisConfig;

/// Alias for the Tsallis conditional transfer entropy configuration
/// ([`TsallisConfig`]).
pub type TsallisCteConfig = TsallisConfig;

fn validate_k(k: usize) -> Result<(), ExpfamError> {
    if k == 0 {
        return Err(ExpfamError::InvalidK { k });
    }
    Ok(())
}

fn validate_alpha(alpha: f64) -> Result<(), ExpfamError> {
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err(ExpfamError::InvalidAlpha { alpha });
    }
    Ok(())
}

fn validate_q(q: f64) -> Result<(), ExpfamError> {
    if !(q.is_finite() && q > 0.0) {
        return Err(ExpfamError::InvalidQ { q });
    }
    Ok(())
}

fn validate_base(base: f64) -> Result<(), ExpfamError> {
    if !(base.is_finite() && base > 0.0 && base != 1.0) {
        return Err(ExpfamError::InvalidBase { base });
    }
    Ok(())
}

fn validate_metric(metric: MinkowskiP) -> Result<MinkowskiP, ExpfamError> {
    let p = metric.p();
    MinkowskiP::try_new(p).map_err(|_| ExpfamError::InvalidMetric { p })
}

fn validate_embedding(
    src_hist_len: usize,
    dest_hist_len: usize,
    cond_hist_len: Option<usize>,
    step_size: usize,
) -> Result<(), ExpfamError> {
    let histories = [
        ("src_hist_len", Some(src_hist_len)),
        ("dest_hist_len", Some(dest_hist_len)),
        ("cond_hist_len", cond_hist_len),
    ];
    for (field, length) in histories {
        if let Some(length) = length
            && length == 0
        {
            return Err(ExpfamError::InvalidHistory { field, length });
        }
    }
    if step_size == 0 {
        return Err(ExpfamError::InvalidStepSize { step_size });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Borrowed column plans and input validation
// ---------------------------------------------------------------------------

/// One output column backed by a borrowed input view.
#[derive(Clone, Copy)]
struct PlannedColumn<'a> {
    view: ArrayView2<'a, f64>,
    col: usize,
}

/// Runtime column plan referencing borrowed inputs. Building points directly
/// from the plan avoids any intermediate concatenated `Array2`.
struct ColumnPlan<'a> {
    columns: Vec<PlannedColumn<'a>>,
    rows: usize,
}

impl<'a> ColumnPlan<'a> {
    fn from_views(views: &[ArrayView2<'a, f64>], rows: usize) -> Self {
        let mut columns = Vec::new();
        for view in views.iter().copied() {
            for col in 0..view.ncols() {
                columns.push(PlannedColumn { view, col });
            }
        }
        Self { columns, rows }
    }

    fn ncols(&self) -> usize {
        self.columns.len()
    }

    fn get(&self, row: usize, col: usize) -> Result<f64, ExpfamError> {
        let column = self
            .columns
            .get(col)
            .ok_or(ExpfamError::IndexOutOfBounds { row, column: col })?;
        if row >= column.view.nrows() || column.col >= column.view.ncols() {
            return Err(ExpfamError::IndexOutOfBounds { row, column: col });
        }
        Ok(column.view[[row, column.col]])
    }

    fn build_points<const K: usize>(&self) -> Result<Vec<[f64; K]>, ExpfamError> {
        if self.columns.len() != K {
            return Err(ExpfamError::DimensionMismatch {
                expected: K,
                actual: self.columns.len(),
            });
        }
        let mut points = Vec::with_capacity(self.rows);
        for row in 0..self.rows {
            let mut point = [0.0f64; K];
            for (idx, column) in self.columns.iter().enumerate() {
                if row >= column.view.nrows() || column.col >= column.view.ncols() {
                    return Err(ExpfamError::IndexOutOfBounds { row, column: idx });
                }
                point[idx] = column.view[[row, column.col]];
            }
            points.push(point);
        }
        Ok(points)
    }
}

struct ValidatedBlocks {
    rows: usize,
    cols: usize,
}

fn validate_finite_view(
    view: &ArrayView2<'_, f64>,
    column_offset: usize,
) -> Result<(), ExpfamError> {
    for row in 0..view.nrows() {
        for col in 0..view.ncols() {
            if !view[[row, col]].is_finite() {
                return Err(ExpfamError::NonFiniteInput {
                    row,
                    column: column_offset + col,
                });
            }
        }
    }
    Ok(())
}

fn validate_blocks(
    blocks: &[ArrayView2<'_, f64>],
    minimum: usize,
) -> Result<ValidatedBlocks, ExpfamError> {
    let validated = validate_blocks_unbounded(blocks, minimum)?;
    if validated.cols > MAX_DIMENSION {
        return Err(ExpfamError::UnsupportedDimension {
            dimension: validated.cols,
        });
    }
    Ok(validated)
}

/// Validate block counts, rows, columns and finite values without enforcing the
/// per-density-space column cap; callers that combine groups into one density
/// space check the combined dimension themselves.
fn validate_blocks_unbounded(
    blocks: &[ArrayView2<'_, f64>],
    minimum: usize,
) -> Result<ValidatedBlocks, ExpfamError> {
    let actual = blocks.len();
    if actual < minimum {
        return Err(ExpfamError::TooFewVariables { minimum, actual });
    }
    let rows = blocks[0].nrows();
    if rows == 0 {
        return Err(ExpfamError::EmptyData);
    }
    let mut cols = 0usize;
    let mut column_offset = 0usize;
    for (block, view) in blocks.iter().enumerate() {
        if view.nrows() == 0 {
            return Err(ExpfamError::RowCountMismatch {
                expected: rows,
                actual: 0,
            });
        }
        if view.nrows() != rows {
            return Err(ExpfamError::RowCountMismatch {
                expected: rows,
                actual: view.nrows(),
            });
        }
        if view.ncols() == 0 {
            return Err(ExpfamError::EmptyColumns { block });
        }
        validate_finite_view(view, column_offset)?;
        column_offset = column_offset
            .checked_add(view.ncols())
            .ok_or(ExpfamError::DimensionOverflow)?;
        cols = cols
            .checked_add(view.ncols())
            .ok_or(ExpfamError::DimensionOverflow)?;
    }
    Ok(ValidatedBlocks { rows, cols })
}

fn validate_exact_variables(
    variables: &[ArrayView2<'_, f64>],
    expected: usize,
) -> Result<(), ExpfamError> {
    let actual = variables.len();
    if actual < expected {
        return Err(ExpfamError::TooFewVariables {
            minimum: expected,
            actual,
        });
    }
    if actual > expected {
        return Err(ExpfamError::TooManyVariables {
            maximum: expected,
            actual,
        });
    }
    Ok(())
}

fn validate_condition_blocks(
    condition: &[ArrayView2<'_, f64>],
    minimum: usize,
) -> Result<(), ExpfamError> {
    let actual = condition.len();
    if actual < minimum {
        return Err(ExpfamError::TooFewConditionBlocks { minimum, actual });
    }
    Ok(())
}

fn validate_cmi_spaces(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
) -> Result<ValidatedBlocks, ExpfamError> {
    let var_valid = validate_blocks_unbounded(variables, 2)?;
    let cond_valid = validate_blocks_unbounded(condition, 1)?;
    if var_valid.rows != cond_valid.rows {
        return Err(ExpfamError::RowCountMismatch {
            expected: var_valid.rows,
            actual: cond_valid.rows,
        });
    }
    let total = var_valid
        .cols
        .checked_add(cond_valid.cols)
        .ok_or(ExpfamError::DimensionOverflow)?;
    if total > MAX_DIMENSION {
        return Err(ExpfamError::UnsupportedDimension { dimension: total });
    }
    Ok(ValidatedBlocks {
        rows: var_valid.rows,
        cols: total,
    })
}

fn validate_cmi_layout(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
) -> Result<ValidatedBlocks, ExpfamError> {
    validate_exact_variables(variables, 2)?;
    validate_condition_blocks(condition, 1)?;
    validate_cmi_spaces(variables, condition)
}

fn validate_generalized_cmi_layout(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
) -> Result<ValidatedBlocks, ExpfamError> {
    if variables.len() < 2 {
        return Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: variables.len(),
        });
    }
    validate_condition_blocks(condition, 1)?;
    validate_cmi_spaces(variables, condition)
}

fn validate_self_k(k: usize, rows: usize) -> Result<(), ExpfamError> {
    validate_k(k)?;
    if k >= rows {
        return Err(ExpfamError::InsufficientSelfSamples { k, n_samples: rows });
    }
    Ok(())
}

fn validate_cross_k(k: usize, reference_rows: usize) -> Result<(), ExpfamError> {
    validate_k(k)?;
    if k > reference_rows {
        return Err(ExpfamError::InsufficientReferenceSamples {
            k,
            n_samples: reference_rows,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Native noise stage (applied once at measure entry, before embedding)
// ---------------------------------------------------------------------------

struct NoiseRng {
    rng: SmallRng,
    normal: Normal<f64>,
}

impl NoiseRng {
    /// Create the native noise stage, or `None` for zero noise.
    fn new(config: &NoiseConfig) -> Result<Option<Self>, ExpfamError> {
        config.validate()?;
        if config.level == 0.0 {
            return Ok(None);
        }
        let rng = match config.seed {
            Some(seed) => SmallRng::seed_from_u64(seed),
            None => SmallRng::from_rng(thread_rng()).map_err(|error| {
                ExpfamError::RandomSourceFailed {
                    detail: error.to_string(),
                }
            })?,
        };
        let normal = Normal::new(0.0, config.level).map_err(|_| ExpfamError::InvalidNoise {
            noise_level: config.level,
        })?;
        Ok(Some(Self { rng, normal }))
    }

    /// Add independent Gaussian noise once per coordinate of each input block,
    /// in block/row/column order. The caller keeps the returned arrays alive
    /// while plans borrow views of them.
    fn apply_to_blocks(
        &mut self,
        blocks: &[ArrayView2<'_, f64>],
    ) -> Result<Vec<Array2<f64>>, ExpfamError> {
        let Self { rng, normal } = self;
        let mut out = Vec::with_capacity(blocks.len());
        let mut column_offset = 0usize;
        for view in blocks {
            let mut noisy = Array2::<f64>::zeros((view.nrows(), view.ncols()));
            for row in 0..view.nrows() {
                for col in 0..view.ncols() {
                    let value = view[[row, col]] + normal.sample(rng);
                    if !value.is_finite() {
                        return Err(ExpfamError::NonFiniteInput {
                            row,
                            column: column_offset + col,
                        });
                    }
                    noisy[[row, col]] = value;
                }
            }
            column_offset += view.ncols();
            out.push(noisy);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Runtime TE/CTE embedding (oldest-first, matching Python/core slicing)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct EmbeddingParams {
    src_hist_len: usize,
    dest_hist_len: usize,
    cond_hist_len: usize,
    step_size: usize,
}

struct ValidatedTeLayout {
    rows: usize,
    src_cols: usize,
    dest_cols: usize,
    cond_cols: usize,
    max_delay: usize,
    embedded_rows: usize,
    total_dim: usize,
}

fn validate_te_layout(
    source: &[ArrayView2<'_, f64>],
    dest: &[ArrayView2<'_, f64>],
    condition: Option<&[ArrayView2<'_, f64>]>,
    embedding: EmbeddingParams,
) -> Result<ValidatedTeLayout, ExpfamError> {
    validate_embedding(
        embedding.src_hist_len,
        embedding.dest_hist_len,
        condition.map(|_| embedding.cond_hist_len),
        embedding.step_size,
    )?;
    if let Some(condition) = condition {
        validate_condition_blocks(condition, 1)?;
    }
    let src = validate_blocks_unbounded(source, 1)?;
    let dst = validate_blocks_unbounded(dest, 1)?;
    if src.rows != dst.rows {
        return Err(ExpfamError::RowCountMismatch {
            expected: src.rows,
            actual: dst.rows,
        });
    }
    let cond = match condition {
        Some(condition) => {
            let cond = validate_blocks_unbounded(condition, 1)?;
            if src.rows != cond.rows {
                return Err(ExpfamError::RowCountMismatch {
                    expected: src.rows,
                    actual: cond.rows,
                });
            }
            Some(cond)
        }
        None => None,
    };
    let cond_cols = cond.as_ref().map_or(0, |valid| valid.cols);
    let rows = src.rows;
    let max_hist = if cond.is_some() {
        embedding
            .src_hist_len
            .max(embedding.dest_hist_len)
            .max(embedding.cond_hist_len)
    } else {
        embedding.src_hist_len.max(embedding.dest_hist_len)
    };
    let max_delay = max_hist
        .checked_mul(embedding.step_size)
        .ok_or(ExpfamError::DimensionOverflow)?;

    let src_dim = src
        .cols
        .checked_mul(embedding.src_hist_len)
        .ok_or(ExpfamError::DimensionOverflow)?;
    let dest_hist_dim = dst
        .cols
        .checked_mul(embedding.dest_hist_len)
        .ok_or(ExpfamError::DimensionOverflow)?;
    let dest_dim = dest_hist_dim
        .checked_add(dst.cols)
        .ok_or(ExpfamError::DimensionOverflow)?;
    let cond_dim = match cond {
        Some(_) => cond_cols
            .checked_mul(embedding.cond_hist_len)
            .ok_or(ExpfamError::DimensionOverflow)?,
        None => 0,
    };
    let total_dim = src_dim
        .checked_add(dest_dim)
        .and_then(|dim| dim.checked_add(cond_dim))
        .ok_or(ExpfamError::DimensionOverflow)?;
    if total_dim > MAX_DIMENSION {
        return Err(ExpfamError::UnsupportedDimension {
            dimension: total_dim,
        });
    }
    if max_delay >= rows {
        return Err(ExpfamError::MaxDelayExceedsData {
            max_delay,
            n_samples: rows,
        });
    }
    let embedded_rows = (rows - max_delay).div_ceil(embedding.step_size);
    Ok(ValidatedTeLayout {
        rows,
        src_cols: src.cols,
        dest_cols: dst.cols,
        cond_cols,
        max_delay,
        embedded_rows,
        total_dim,
    })
}

struct EmbeddedObservations {
    dest_future: Array2<f64>,
    dest_history: Array2<f64>,
    src_history: Array2<f64>,
    cond_history: Option<Array2<f64>>,
}

fn copy_plan_row(
    out: &mut Array2<f64>,
    out_row: usize,
    out_col_start: usize,
    plan: &ColumnPlan<'_>,
    input_row: usize,
) -> Result<(), ExpfamError> {
    for col in 0..plan.ncols() {
        out[[out_row, out_col_start + col]] = plan.get(input_row, col)?;
    }
    Ok(())
}

fn embed_observations(
    source: &[ArrayView2<'_, f64>],
    dest: &[ArrayView2<'_, f64>],
    condition: Option<&[ArrayView2<'_, f64>]>,
    embedding: EmbeddingParams,
    layout: &ValidatedTeLayout,
) -> Result<EmbeddedObservations, ExpfamError> {
    let src_plan = ColumnPlan::from_views(source, layout.rows);
    let dest_plan = ColumnPlan::from_views(dest, layout.rows);
    let cond_plan = condition.map(|views| ColumnPlan::from_views(views, layout.rows));
    if src_plan.ncols() != layout.src_cols
        || dest_plan.ncols() != layout.dest_cols
        || cond_plan.as_ref().map_or(0, ColumnPlan::ncols) != layout.cond_cols
    {
        return Err(ExpfamError::DimensionMismatch {
            expected: layout.total_dim,
            actual: src_plan.ncols() + dest_plan.ncols(),
        });
    }

    let rows = layout.embedded_rows;
    let mut dest_future = Array2::zeros((rows, layout.dest_cols));
    let mut dest_history = Array2::zeros((rows, layout.dest_cols * embedding.dest_hist_len));
    let mut src_history = Array2::zeros((rows, layout.src_cols * embedding.src_hist_len));
    let mut cond_history = cond_plan
        .as_ref()
        .map(|plan| Array2::zeros((rows, plan.ncols() * embedding.cond_hist_len)));

    for (out_row, base_idx) in (layout.max_delay..layout.rows)
        .step_by(embedding.step_size)
        .enumerate()
    {
        copy_plan_row(&mut dest_future, out_row, 0, &dest_plan, base_idx)?;

        for lag in 0..embedding.dest_hist_len {
            let back = (embedding.dest_hist_len - lag) * embedding.step_size;
            let input_row = base_idx
                .checked_sub(back)
                .ok_or(ExpfamError::IndexOutOfBounds {
                    row: base_idx,
                    column: lag,
                })?;
            copy_plan_row(
                &mut dest_history,
                out_row,
                lag * layout.dest_cols,
                &dest_plan,
                input_row,
            )?;
        }
        for lag in 0..embedding.src_hist_len {
            let back = (embedding.src_hist_len - lag) * embedding.step_size;
            let input_row = base_idx
                .checked_sub(back)
                .ok_or(ExpfamError::IndexOutOfBounds {
                    row: base_idx,
                    column: lag,
                })?;
            copy_plan_row(
                &mut src_history,
                out_row,
                lag * layout.src_cols,
                &src_plan,
                input_row,
            )?;
        }
        if let (Some(cond_plan), Some(cond_history)) = (&cond_plan, cond_history.as_mut()) {
            for lag in 0..embedding.cond_hist_len {
                let back = (embedding.cond_hist_len - lag) * embedding.step_size;
                let input_row =
                    base_idx
                        .checked_sub(back)
                        .ok_or(ExpfamError::IndexOutOfBounds {
                            row: base_idx,
                            column: lag,
                        })?;
                copy_plan_row(
                    cond_history,
                    out_row,
                    lag * layout.cond_cols,
                    cond_plan,
                    input_row,
                )?;
            }
        }
    }

    Ok(EmbeddedObservations {
        dest_future,
        dest_history,
        src_history,
        cond_history,
    })
}

fn embedding_params(
    src_hist_len: usize,
    dest_hist_len: usize,
    cond_hist_len: usize,
    step_size: usize,
) -> EmbeddingParams {
    EmbeddingParams {
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
    }
}

// ---------------------------------------------------------------------------
// Generalized runtime KSG MI/CMI engine
// ---------------------------------------------------------------------------

macro_rules! dispatch_const_k {
    ($dimension:expr, $func:ident $(, $arg:expr)*) => {
        match $dimension {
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
            dimension => Err(ExpfamError::UnsupportedDimension { dimension }),
        }
    };
}

trait MarginalCounter: Send + Sync {
    fn sample_count(&self) -> usize;
    /// Raw neighbour count around sample `index`, self included, using the same
    /// strict/inclusive sorted-space scan as the const-generic KSG paths.
    fn count_within_at(&self, index: usize, eps: f64, exclusive: bool) -> usize;
}

struct ConstMarginal<const D: usize> {
    points: Vec<[f64; D]>,
    sorted: SortedSpace<D>,
}

impl<const D: usize> MarginalCounter for ConstMarginal<D> {
    fn sample_count(&self) -> usize {
        self.points.len()
    }

    fn count_within_at(&self, index: usize, eps: f64, exclusive: bool) -> usize {
        let Some(point) = self.points.get(index) else {
            return 0;
        };
        self.sorted.count_within(point, eps, exclusive)
    }
}

fn build_const_marginal<const D: usize>(
    plan: &ColumnPlan<'_>,
    metric: MinkowskiP,
) -> Result<Box<dyn MarginalCounter>, ExpfamError> {
    let points = plan.build_points::<D>()?;
    let sorted = SortedSpace::new(points.clone(), metric);
    Ok(Box::new(ConstMarginal { points, sorted }))
}

fn build_marginal_counter(
    views: &[ArrayView2<'_, f64>],
    rows: usize,
    metric: MinkowskiP,
) -> Result<Box<dyn MarginalCounter>, ExpfamError> {
    let plan = ColumnPlan::from_views(views, rows);
    let dimension = plan.ncols();
    dispatch_const_k!(dimension, build_const_marginal, &plan, metric)
}

fn joint_radii_const<const K: usize>(
    plan: &ColumnPlan<'_>,
    k: usize,
    metric: MinkowskiP,
) -> Result<Vec<f64>, ExpfamError> {
    let points = plan.build_points::<K>()?;
    Ok(kth_neighbor_radii_points::<K>(&points, k, metric))
}

/// Compute joint k-th-neighbor radii through the shared const-K KSG helper.
fn joint_radii(
    plan: &ColumnPlan<'_>,
    k: usize,
    metric: MinkowskiP,
) -> Result<Vec<f64>, ExpfamError> {
    let dimension = plan.ncols();
    dispatch_const_k!(dimension, joint_radii_const, plan, k, metric)
}

#[inline]
fn ksg_marginal_count(
    counter: &dyn MarginalCounter,
    index: usize,
    eps: f64,
    ksg_type: KsgType,
    metric: MinkowskiP,
) -> usize {
    if ksg_type == KsgType::Type1 {
        if eps > 0.0 {
            counter.count_within_at(index, eps, true).saturating_sub(1)
        } else if eps == 0.0 && metric.zero_radius_next_down_counts_coincident() {
            counter.count_within_at(index, 0.0, false)
        } else {
            0
        }
    } else {
        counter.count_within_at(index, eps, false)
    }
}

fn marginal_counts(
    counter: &dyn MarginalCounter,
    n_samples: usize,
    epsilons: &[f64],
    ksg_type: KsgType,
    metric: MinkowskiP,
) -> Result<Vec<f64>, ExpfamError> {
    if counter.sample_count() != n_samples || epsilons.len() != n_samples {
        return Err(ExpfamError::IndexOutOfBounds {
            row: n_samples,
            column: 0,
        });
    }
    #[cfg_attr(not(feature = "parallel"), allow(unused_labels))]
    let counts: Vec<f64> = 'counts: {
        #[cfg(feature = "parallel")]
        if n_samples >= PARALLEL_MIN_QUERIES && rayon::current_num_threads() > 1 {
            break 'counts chunked_map(
                n_samples,
                || (),
                |_, i| ksg_marginal_count(counter, i, epsilons[i], ksg_type, metric) as f64,
            );
        }
        let mut counts = Vec::with_capacity(n_samples);
        for (i, &eps) in epsilons.iter().enumerate() {
            counts.push(ksg_marginal_count(counter, i, eps, ksg_type, metric) as f64);
        }
        counts
    };
    Ok(counts)
}

fn ksg_mi_local(
    variable_views: &[ArrayView2<'_, f64>],
    rows: usize,
    config: &KsgConfig,
    metric: MinkowskiP,
) -> Result<Array1<f64>, ExpfamError> {
    let joint_plan = ColumnPlan::from_views(variable_views, rows);
    let epsilons = joint_radii(&joint_plan, config.k, metric)?;

    let mut marginal_counts_all = Vec::with_capacity(variable_views.len());
    for view in variable_views {
        let counter = build_marginal_counter(std::slice::from_ref(view), rows, metric)?;
        marginal_counts_all.push(marginal_counts(
            counter.as_ref(),
            rows,
            &epsilons,
            config.ksg_type,
            metric,
        )?);
    }

    let ln_base = config.base.ln();
    let inv_ln_base = 1.0 / ln_base;
    let digamma_k = digamma(config.k as f64);
    let inv_k = 1.0 / (config.k as f64);
    let term_n = (variable_views.len() as f64 - 1.0) * digamma(rows as f64);

    let mut local = Array1::zeros(rows);
    for i in 0..rows {
        if config.ksg_type == KsgType::Type1 {
            let mut sum_psi_ni_plus_1 = 0.0;
            for counts in &marginal_counts_all {
                sum_psi_ni_plus_1 += digamma(counts[i] + 1.0);
            }
            local[i] = (digamma_k - sum_psi_ni_plus_1 + term_n) * inv_ln_base;
        } else {
            let mut sum_psi_ni = 0.0;
            for counts in &marginal_counts_all {
                sum_psi_ni += digamma(counts[i]);
            }
            local[i] = (digamma_k - inv_k - sum_psi_ni + term_n) * inv_ln_base;
        }
    }
    Ok(local)
}

fn ksg_cmi_local(
    x_view: ArrayView2<'_, f64>,
    y_view: ArrayView2<'_, f64>,
    condition_views: &[ArrayView2<'_, f64>],
    rows: usize,
    config: &KsgConfig,
    metric: MinkowskiP,
) -> Result<Array1<f64>, ExpfamError> {
    let mut joint_views = Vec::with_capacity(2 + condition_views.len());
    joint_views.push(x_view);
    joint_views.push(y_view);
    joint_views.extend_from_slice(condition_views);
    let joint_plan = ColumnPlan::from_views(&joint_views, rows);
    let epsilons = joint_radii(&joint_plan, config.k, metric)?;

    let mut xz_views = Vec::with_capacity(1 + condition_views.len());
    xz_views.push(x_view);
    xz_views.extend_from_slice(condition_views);
    let mut yz_views = Vec::with_capacity(1 + condition_views.len());
    yz_views.push(y_view);
    yz_views.extend_from_slice(condition_views);

    let xz_counter = build_marginal_counter(&xz_views, rows, metric)?;
    let yz_counter = build_marginal_counter(&yz_views, rows, metric)?;
    let z_counter = build_marginal_counter(condition_views, rows, metric)?;
    let count_xz = marginal_counts(
        xz_counter.as_ref(),
        rows,
        &epsilons,
        config.ksg_type,
        metric,
    )?;
    let count_yz = marginal_counts(
        yz_counter.as_ref(),
        rows,
        &epsilons,
        config.ksg_type,
        metric,
    )?;
    let count_z = marginal_counts(z_counter.as_ref(), rows, &epsilons, config.ksg_type, metric)?;

    let ln_base = config.base.ln();
    let inv_ln_base = 1.0 / ln_base;
    let digamma_k = digamma(config.k as f64);
    let inv_k = 1.0 / (config.k as f64);

    let mut local = Array1::zeros(rows);
    for i in 0..rows {
        let (cxz, cyz, cz) = (count_xz[i], count_yz[i], count_z[i]);
        if config.ksg_type == KsgType::Type1 {
            local[i] = (digamma_k + digamma(cz + 1.0) - digamma(cxz + 1.0) - digamma(cyz + 1.0))
                * inv_ln_base;
        } else {
            local[i] =
                (digamma_k - inv_k + digamma(cz) - digamma(cxz) - digamma(cyz)) * inv_ln_base;
        }
    }
    Ok(local)
}

fn measure_result_from_local(local: Array1<f64>, output: OutputRequest) -> MeasureResult {
    let global = local.mean().unwrap_or(0.0);
    match output {
        OutputRequest::GlobalOnly => MeasureResult {
            global,
            local: None,
        },
        OutputRequest::LocalAndGlobal => MeasureResult {
            global,
            local: Some(local),
        },
    }
}

// ---------------------------------------------------------------------------
// Shared runtime dimension dispatcher and const-K engine wrapper
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum BuildSpec<'a> {
    Kl(&'a KlConfig),
    Renyi(&'a RenyiConfig),
    Tsallis(&'a TsallisConfig),
}

enum ConstEngine<const K: usize> {
    Kl(KozachenkoLeonenkoEntropy<K>),
    Renyi(RenyiEntropy<K>),
    Tsallis(TsallisEntropy<K>),
}

struct ConstSpace<const K: usize> {
    engine: ConstEngine<K>,
}

/// Measure result, scaled with the configured logarithm base (natural log by
/// default when `base = e`).
#[derive(Clone, Debug, PartialEq)]
pub struct MeasureResult {
    /// Global measure value, using the configured base scaling and the
    /// core/Python contract for the selected estimator. For entropy/joint
    /// entropy with `LocalAndGlobal`, this is the mean of `local` in row order.
    pub global: f64,
    /// Optional local base-scaled values in input row order. Cross-entropy and
    /// global-only requests return `None`; Rényi/Tsallis always return `None`.
    pub local: Option<Array1<f64>>,
}

/// Type-erased density space. Measure entry points only see this trait, so
/// formulas and validation are compiled once rather than once per const-K arm.
trait RuntimeSpace: Any {
    fn as_any(&self) -> &dyn Any;
    fn dimension(&self) -> usize;
    fn entropy(
        &self,
        output: OutputRequest,
        workers: WorkerPolicy,
    ) -> Result<MeasureResult, ExpfamError>;
    fn cross_entropy(
        &self,
        query: &dyn RuntimeSpace,
        workers: WorkerPolicy,
    ) -> Result<MeasureResult, ExpfamError>;
}

impl<const K: usize> RuntimeSpace for ConstSpace<K> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn dimension(&self) -> usize {
        K
    }

    fn entropy(
        &self,
        output: OutputRequest,
        workers: WorkerPolicy,
    ) -> Result<MeasureResult, ExpfamError> {
        run_worker_policy(workers, || match &self.engine {
            ConstEngine::Kl(estimator) => {
                let n = estimator.nd.n;
                if n == 0 {
                    return Err(ExpfamError::EmptyData);
                }
                match output {
                    OutputRequest::GlobalOnly => Ok(MeasureResult {
                        global: estimator.global_value(),
                        local: None,
                    }),
                    OutputRequest::LocalAndGlobal => {
                        let local = estimator.local_values();
                        let global = local.iter().sum::<f64>() / n as f64;
                        Ok(MeasureResult {
                            global,
                            local: Some(local),
                        })
                    }
                }
            }
            ConstEngine::Renyi(estimator) => match output {
                OutputRequest::GlobalOnly => Ok(MeasureResult {
                    global: estimator.global_value(),
                    local: None,
                }),
                OutputRequest::LocalAndGlobal => Err(ExpfamError::LocalValuesUnsupported {
                    measure: "Renyi entropy",
                }),
            },
            ConstEngine::Tsallis(estimator) => match output {
                OutputRequest::GlobalOnly => Ok(MeasureResult {
                    global: estimator.global_value(),
                    local: None,
                }),
                OutputRequest::LocalAndGlobal => Err(ExpfamError::LocalValuesUnsupported {
                    measure: "Tsallis entropy",
                }),
            },
        })
    }

    fn cross_entropy(
        &self,
        query: &dyn RuntimeSpace,
        workers: WorkerPolicy,
    ) -> Result<MeasureResult, ExpfamError> {
        let query = query
            .as_any()
            .downcast_ref::<ConstSpace<K>>()
            .ok_or_else(|| ExpfamError::DimensionMismatch {
                expected: K,
                actual: query.dimension(),
            })?;
        run_worker_policy(workers, || {
            let global = match (&self.engine, &query.engine) {
                (ConstEngine::Kl(reference), ConstEngine::Kl(query)) => {
                    query.cross_entropy(reference)
                }
                (ConstEngine::Renyi(reference), ConstEngine::Renyi(query)) => {
                    query.cross_entropy(reference)
                }
                (ConstEngine::Tsallis(reference), ConstEngine::Tsallis(query)) => {
                    query.cross_entropy(reference)
                }
                _ => {
                    return Err(ExpfamError::InvalidConfig {
                        detail: "cross-entropy spaces must use the same estimator family"
                            .to_string(),
                    });
                }
            };
            Ok(MeasureResult {
                global,
                local: None,
            })
        })
    }
}

fn build_const_space<const K: usize>(
    plan: &ColumnPlan<'_>,
    spec: BuildSpec<'_>,
) -> Result<ConstSpace<K>, ExpfamError> {
    let points = plan.build_points::<K>()?;
    let nd = NdDataset::<K>::from_points(points);
    let engine = match spec {
        BuildSpec::Kl(config) => {
            let metric = validate_metric(config.metric)?;
            ConstEngine::Kl(KozachenkoLeonenkoEntropy {
                nd,
                k: config.k,
                ksg_type: config.ksg_type,
                base: config.base,
                // Noise is applied explicitly once by `NoiseRng` before this
                // space is constructed; keep the const engine at zero so it can
                // never re-apply hidden noise in future paths.
                noise_level: 0.0,
                metric,
                force_cpu: config.force_cpu,
            })
        }
        BuildSpec::Renyi(config) => {
            let metric = validate_metric(config.metric)?;
            ConstEngine::Renyi(RenyiEntropy {
                nd,
                k: config.k,
                alpha: config.alpha,
                base: config.base,
                noise_level: 0.0,
                metric,
                force_cpu: config.force_cpu,
            })
        }
        BuildSpec::Tsallis(config) => {
            let metric = validate_metric(config.metric)?;
            ConstEngine::Tsallis(TsallisEntropy {
                nd,
                k: config.k,
                q: config.q,
                base: config.base,
                noise_level: 0.0,
                metric,
                force_cpu: config.force_cpu,
            })
        }
    };
    Ok(ConstSpace { engine })
}

/// The single shared runtime-dimension dispatch match (`K = 1..=32`). The
/// branch runs once per density space, outside all hot inner loops.
fn build_space(
    plan: &ColumnPlan<'_>,
    spec: BuildSpec<'_>,
) -> Result<Box<dyn RuntimeSpace>, ExpfamError> {
    match plan.ncols() {
        0 => Err(ExpfamError::EmptyColumns { block: 0 }),
        1 => Ok(Box::new(build_const_space::<1>(plan, spec)?)),
        2 => Ok(Box::new(build_const_space::<2>(plan, spec)?)),
        3 => Ok(Box::new(build_const_space::<3>(plan, spec)?)),
        4 => Ok(Box::new(build_const_space::<4>(plan, spec)?)),
        5 => Ok(Box::new(build_const_space::<5>(plan, spec)?)),
        6 => Ok(Box::new(build_const_space::<6>(plan, spec)?)),
        7 => Ok(Box::new(build_const_space::<7>(plan, spec)?)),
        8 => Ok(Box::new(build_const_space::<8>(plan, spec)?)),
        9 => Ok(Box::new(build_const_space::<9>(plan, spec)?)),
        10 => Ok(Box::new(build_const_space::<10>(plan, spec)?)),
        11 => Ok(Box::new(build_const_space::<11>(plan, spec)?)),
        12 => Ok(Box::new(build_const_space::<12>(plan, spec)?)),
        13 => Ok(Box::new(build_const_space::<13>(plan, spec)?)),
        14 => Ok(Box::new(build_const_space::<14>(plan, spec)?)),
        15 => Ok(Box::new(build_const_space::<15>(plan, spec)?)),
        16 => Ok(Box::new(build_const_space::<16>(plan, spec)?)),
        17 => Ok(Box::new(build_const_space::<17>(plan, spec)?)),
        18 => Ok(Box::new(build_const_space::<18>(plan, spec)?)),
        19 => Ok(Box::new(build_const_space::<19>(plan, spec)?)),
        20 => Ok(Box::new(build_const_space::<20>(plan, spec)?)),
        21 => Ok(Box::new(build_const_space::<21>(plan, spec)?)),
        22 => Ok(Box::new(build_const_space::<22>(plan, spec)?)),
        23 => Ok(Box::new(build_const_space::<23>(plan, spec)?)),
        24 => Ok(Box::new(build_const_space::<24>(plan, spec)?)),
        25 => Ok(Box::new(build_const_space::<25>(plan, spec)?)),
        26 => Ok(Box::new(build_const_space::<26>(plan, spec)?)),
        27 => Ok(Box::new(build_const_space::<27>(plan, spec)?)),
        28 => Ok(Box::new(build_const_space::<28>(plan, spec)?)),
        29 => Ok(Box::new(build_const_space::<29>(plan, spec)?)),
        30 => Ok(Box::new(build_const_space::<30>(plan, spec)?)),
        31 => Ok(Box::new(build_const_space::<31>(plan, spec)?)),
        32 => Ok(Box::new(build_const_space::<32>(plan, spec)?)),
        dimension => Err(ExpfamError::UnsupportedDimension { dimension }),
    }
}

// ---------------------------------------------------------------------------
// Shared runner helpers
// ---------------------------------------------------------------------------

fn run_entropy(
    views: &[ArrayView2<'_, f64>],
    rows: usize,
    spec: BuildSpec<'_>,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    let plan = ColumnPlan::from_views(views, rows);
    let space = build_space(&plan, spec)?;
    space.entropy(output, workers)
}

fn run_cross_entropy(
    p_views: &[ArrayView2<'_, f64>],
    q_views: &[ArrayView2<'_, f64>],
    p_rows: usize,
    q_rows: usize,
    spec: BuildSpec<'_>,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    let p_plan = ColumnPlan::from_views(p_views, p_rows);
    let q_plan = ColumnPlan::from_views(q_views, q_rows);
    let p_space = build_space(&p_plan, spec)?;
    let q_space = build_space(&q_plan, spec)?;
    q_space.cross_entropy(p_space.as_ref(), workers)
}

// ---------------------------------------------------------------------------
// Worker policy execution and scoped pool cache
// ---------------------------------------------------------------------------

#[cfg(feature = "parallel")]
fn run_worker_policy<T, F>(workers: WorkerPolicy, f: F) -> Result<T, ExpfamError>
where
    F: FnOnce() -> Result<T, ExpfamError> + Send,
    T: Send,
{
    workers.validate()?;
    match workers {
        WorkerPolicy::Default => f(),
        WorkerPolicy::Serial | WorkerPolicy::Threads(1) => scoped_pool(1)?.install(f),
        WorkerPolicy::Threads(threads) => scoped_pool(threads)?.install(f),
    }
}

#[cfg(not(feature = "parallel"))]
fn run_worker_policy<T, F>(workers: WorkerPolicy, f: F) -> Result<T, ExpfamError>
where
    F: FnOnce() -> Result<T, ExpfamError>,
{
    workers.validate()?;
    // Feature-off builds have no Rayon pools: Default, Serial and Threads(n)
    // all execute serially on the calling thread (or via the GPU tier when
    // eligible). This is the documented defined behavior for `parallel`-off.
    let _ = workers;
    f()
}

#[cfg(feature = "parallel")]
fn scoped_pool(threads: usize) -> Result<std::sync::Arc<rayon::ThreadPool>, ExpfamError> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let pools = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = pools.lock().map_err(|_| ExpfamError::WorkerPoolFailed {
            workers: threads,
            detail: "worker pool cache is poisoned".to_string(),
        })?;
        if let Some(pool) = guard.get(&threads) {
            return Ok(Arc::clone(pool));
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| ExpfamError::WorkerPoolFailed {
            workers: threads,
            detail: error.to_string(),
        })?;
    let pool = Arc::new(pool);
    let mut guard = pools.lock().map_err(|_| ExpfamError::WorkerPoolFailed {
        workers: threads,
        detail: "worker pool cache is poisoned".to_string(),
    })?;
    Ok(Arc::clone(guard.entry(threads).or_insert(pool)))
}

// ---------------------------------------------------------------------------
// Public measure entry points
// ---------------------------------------------------------------------------

/// Kozachenko-Leonenko entropy / joint entropy over one or more variable
/// blocks.
///
/// Columns are concatenated in block order into one density space. Local
/// values follow the core KL conventions: length equals the sample count in
/// row order, and zero-distance points contribute `0.0`. Global is the full-N
/// mean of the local values.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` sample bounds, or invalid noise.
pub fn kl_entropy(
    variables: &[ArrayView2<'_, f64>],
    config: &KlConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_blocks(variables, 1)?;
    validate_self_k(config.k, validated.rows)?;
    let mut noise = NoiseRng::new(&config.noise)?;
    let rows = validated.rows;
    let spec = BuildSpec::Kl(config);
    match noise.as_mut() {
        Some(noise) => {
            let owned = noise.apply_to_blocks(variables)?;
            let views: Vec<ArrayView2<'_, f64>> = owned.iter().map(|block| block.view()).collect();
            run_entropy(&views, rows, spec, output, workers)
        }
        None => run_entropy(variables, rows, spec, output, workers),
    }
}

/// Kozachenko-Leonenko cross-entropy `H_KL(P || Q)` over variable blocks.
///
/// P blocks are query points and may have a different row count from the Q
/// reference blocks; both must have the same total column count and non-empty
/// rows, and `k <= len(Q)` is required. Cross-entropy returns a global value
/// only (`local` is always `None`).
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows/columns, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` reference bounds, or invalid noise.
pub fn kl_cross_entropy(
    p_variables: &[ArrayView2<'_, f64>],
    q_variables: &[ArrayView2<'_, f64>],
    config: &KlConfig,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let p_valid = validate_blocks(p_variables, 1)?;
    let q_valid = validate_blocks(q_variables, 1)?;
    if p_valid.cols != q_valid.cols {
        return Err(ExpfamError::DimensionMismatch {
            expected: q_valid.cols,
            actual: p_valid.cols,
        });
    }
    validate_cross_k(config.k, q_valid.rows)?;
    let mut noise = NoiseRng::new(&config.noise)?;
    let spec = BuildSpec::Kl(config);
    let (p_rows, q_rows) = (p_valid.rows, q_valid.rows);
    match noise.as_mut() {
        Some(noise) => {
            let p_owned = noise.apply_to_blocks(p_variables)?;
            let q_owned = noise.apply_to_blocks(q_variables)?;
            let p_views: Vec<ArrayView2<'_, f64>> =
                p_owned.iter().map(|block| block.view()).collect();
            let q_views: Vec<ArrayView2<'_, f64>> =
                q_owned.iter().map(|block| block.view()).collect();
            run_cross_entropy(&p_views, &q_views, p_rows, q_rows, spec, workers)
        }
        None => run_cross_entropy(p_variables, q_variables, p_rows, q_rows, spec, workers),
    }
}

/// Rényi entropy / joint entropy over one or more variable blocks.
///
/// Global-only; local values are not implemented (matching the core/Python
/// Rényi estimator) and [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`]. Native noise (when enabled) is
/// applied once at measure entry in variable-block order and row-major within
/// each block before the density space is built.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` sample bounds, invalid noise, or unsupported
/// local output.
pub fn renyi_entropy(
    variables: &[ArrayView2<'_, f64>],
    config: &RenyiConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_blocks(variables, 1)?;
    validate_self_k(config.k, validated.rows)?;
    if output == OutputRequest::LocalAndGlobal {
        return Err(ExpfamError::LocalValuesUnsupported {
            measure: "Renyi entropy",
        });
    }
    let rows = validated.rows;
    let spec = BuildSpec::Renyi(config);
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let owned = noise.apply_to_blocks(variables)?;
            let views: Vec<ArrayView2<'_, f64>> = owned.iter().map(|block| block.view()).collect();
            run_entropy(&views, rows, spec, output, workers)
        }
        None => run_entropy(variables, rows, spec, output, workers),
    }
}

/// Rényi cross-entropy `H_alpha(P || Q)` over variable blocks (global only).
///
/// P blocks are query points and may have a different row count from the Q
/// reference blocks; both must have the same total column count and non-empty
/// rows, and `k <= len(Q)` is required. The result is global only (`local` is
/// always `None`). Native noise (when enabled) uses one RNG stage for the P
/// query blocks in order and then the Q reference blocks in order before both
/// spaces are built.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows/columns, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` reference bounds, or invalid noise.
pub fn renyi_cross_entropy(
    p_variables: &[ArrayView2<'_, f64>],
    q_variables: &[ArrayView2<'_, f64>],
    config: &RenyiConfig,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let p_valid = validate_blocks(p_variables, 1)?;
    let q_valid = validate_blocks(q_variables, 1)?;
    if p_valid.cols != q_valid.cols {
        return Err(ExpfamError::DimensionMismatch {
            expected: q_valid.cols,
            actual: p_valid.cols,
        });
    }
    validate_cross_k(config.k, q_valid.rows)?;
    let spec = BuildSpec::Renyi(config);
    let (p_rows, q_rows) = (p_valid.rows, q_valid.rows);
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let p_owned = noise.apply_to_blocks(p_variables)?;
            let q_owned = noise.apply_to_blocks(q_variables)?;
            let p_views: Vec<ArrayView2<'_, f64>> =
                p_owned.iter().map(|block| block.view()).collect();
            let q_views: Vec<ArrayView2<'_, f64>> =
                q_owned.iter().map(|block| block.view()).collect();
            run_cross_entropy(&p_views, &q_views, p_rows, q_rows, spec, workers)
        }
        None => run_cross_entropy(p_variables, q_variables, p_rows, q_rows, spec, workers),
    }
}

/// Tsallis entropy / joint entropy over one or more variable blocks.
///
/// Global-only; local values are not implemented (matching the core/Python
/// Tsallis estimator) and [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`]. For `q != 1`, `config.base` is
/// ignored and the natural base-independent value is returned. Native noise
/// (when enabled) is applied once at measure entry in variable-block order and
/// row-major within each block before the density space is built.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` sample bounds, invalid noise, or unsupported
/// local output.
pub fn tsallis_entropy(
    variables: &[ArrayView2<'_, f64>],
    config: &TsallisConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_blocks(variables, 1)?;
    validate_self_k(config.k, validated.rows)?;
    if output == OutputRequest::LocalAndGlobal {
        return Err(ExpfamError::LocalValuesUnsupported {
            measure: "Tsallis entropy",
        });
    }
    let rows = validated.rows;
    let spec = BuildSpec::Tsallis(config);
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let owned = noise.apply_to_blocks(variables)?;
            let views: Vec<ArrayView2<'_, f64>> = owned.iter().map(|block| block.view()).collect();
            run_entropy(&views, rows, spec, output, workers)
        }
        None => run_entropy(variables, rows, spec, output, workers),
    }
}

/// Tsallis cross-entropy `H_q(P || Q)` over variable blocks (global only).
///
/// P blocks are query points and may have a different row count from the Q
/// reference blocks; both must have the same total column count and non-empty
/// rows, and `k <= len(Q)` is required. The result is global only (`local` is
/// always `None`). For `q != 1`, `config.base` is ignored and the natural
/// base-independent value is returned. Native noise (when enabled) uses one
/// RNG stage for the P query blocks in order and then the Q reference blocks in
/// order before both spaces are built.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows/columns, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` reference bounds, or invalid noise.
pub fn tsallis_cross_entropy(
    p_variables: &[ArrayView2<'_, f64>],
    q_variables: &[ArrayView2<'_, f64>],
    config: &TsallisConfig,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let p_valid = validate_blocks(p_variables, 1)?;
    let q_valid = validate_blocks(q_variables, 1)?;
    if p_valid.cols != q_valid.cols {
        return Err(ExpfamError::DimensionMismatch {
            expected: q_valid.cols,
            actual: p_valid.cols,
        });
    }
    validate_cross_k(config.k, q_valid.rows)?;
    let spec = BuildSpec::Tsallis(config);
    let (p_rows, q_rows) = (p_valid.rows, q_valid.rows);
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let p_owned = noise.apply_to_blocks(p_variables)?;
            let q_owned = noise.apply_to_blocks(q_variables)?;
            let p_views: Vec<ArrayView2<'_, f64>> =
                p_owned.iter().map(|block| block.view()).collect();
            let q_views: Vec<ArrayView2<'_, f64>> =
                q_owned.iter().map(|block| block.view()).collect();
            run_cross_entropy(&p_views, &q_views, p_rows, q_rows, spec, workers)
        }
        None => run_cross_entropy(p_variables, q_variables, p_rows, q_rows, spec, workers),
    }
}

/// KSG mutual information over one or more variable blocks.
///
/// Each block is one variable and may contain several columns; all blocks are
/// concatenated in order into the joint density space. The generalized KSG
/// formula matches the core 2..=6 variable estimators and extends to arbitrary
/// variable counts as long as the combined joint dimension is at most
/// [`MAX_DIMENSION`]. Local values follow the core KSG convention (base-scaled
/// per-sample values in row order) and the global value is their mean.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, fewer than
/// two or empty blocks, mismatched rows, non-finite values, combined dimensions
/// above [`MAX_DIMENSION`], invalid `k` sample bounds, or invalid noise.
pub fn ksg_mi(
    variables: &[ArrayView2<'_, f64>],
    config: &KsgConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_blocks(variables, 2)?;
    validate_self_k(config.k, validated.rows)?;
    let metric = validate_metric(config.metric)?;
    let rows = validated.rows;
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let owned = noise.apply_to_blocks(variables)?;
            let views: Vec<ArrayView2<'_, f64>> = owned.iter().map(|block| block.view()).collect();
            run_worker_policy(workers, || {
                let local = ksg_mi_local(&views, rows, config, metric)?;
                Ok(measure_result_from_local(local, output))
            })
        }
        None => run_worker_policy(workers, || {
            let local = ksg_mi_local(variables, rows, config, metric)?;
            Ok(measure_result_from_local(local, output))
        }),
    }
}

/// KSG conditional mutual information `I(X; Y | Z)` over two data variable
/// blocks and one or more condition blocks.
///
/// `variables` must contain exactly two blocks (`X`, `Y`); `condition` blocks
/// are concatenated in order into the conditioning space `Z`. Local values
/// follow the core KSG CMI convention (base-scaled per-sample values in row
/// order) and the global value is their mean.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, a variable
/// block count other than two, missing/empty condition blocks, mismatched rows,
/// non-finite values, combined joint dimension above [`MAX_DIMENSION`], invalid
/// `k` sample bounds, or invalid noise.
pub fn ksg_cmi(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    config: &KsgConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_cmi_layout(variables, condition)?;
    validate_self_k(config.k, validated.rows)?;
    let metric = validate_metric(config.metric)?;
    let rows = validated.rows;
    let x_view = variables[0];
    let y_view = variables[1];
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let var_owned = noise.apply_to_blocks(variables)?;
            let cond_owned = noise.apply_to_blocks(condition)?;
            let var_views: Vec<ArrayView2<'_, f64>> =
                var_owned.iter().map(|block| block.view()).collect();
            let cond_views: Vec<ArrayView2<'_, f64>> =
                cond_owned.iter().map(|block| block.view()).collect();
            run_worker_policy(workers, || {
                let local = ksg_cmi_local(
                    var_views[0],
                    var_views[1],
                    &cond_views,
                    rows,
                    config,
                    metric,
                )?;
                Ok(measure_result_from_local(local, output))
            })
        }
        None => run_worker_policy(workers, || {
            let local = ksg_cmi_local(x_view, y_view, condition, rows, config, metric)?;
            Ok(measure_result_from_local(local, output))
        }),
    }
}

fn renyi_without_native_noise(config: &RenyiConfig) -> RenyiConfig {
    let mut clean = config.clone();
    clean.noise = NoiseConfig::none();
    clean
}

fn tsallis_without_native_noise(config: &TsallisConfig) -> TsallisConfig {
    let mut clean = config.clone();
    clean.noise = NoiseConfig::none();
    clean
}

fn renyi_mi_views(
    variables: &[ArrayView2<'_, f64>],
    rows: usize,
    config: &RenyiConfig,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    let mut marginal_sum = 0.0;
    for view in variables {
        let marginal = run_entropy(
            std::slice::from_ref(view),
            rows,
            BuildSpec::Renyi(config),
            OutputRequest::GlobalOnly,
            workers,
        )?;
        marginal_sum += marginal.global;
    }
    let joint = run_entropy(
        variables,
        rows,
        BuildSpec::Renyi(config),
        OutputRequest::GlobalOnly,
        workers,
    )?;
    Ok(MeasureResult {
        global: marginal_sum - joint.global,
        local: None,
    })
}

fn renyi_cmi_views(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    rows: usize,
    config: &RenyiConfig,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    let Some(first) = variables.first() else {
        return Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 0,
        });
    };
    let mut space_views = Vec::with_capacity(1 + condition.len());
    space_views.push(*first);
    space_views.extend_from_slice(condition);
    let mut marginal_sum = run_entropy(
        &space_views,
        rows,
        BuildSpec::Renyi(config),
        OutputRequest::GlobalOnly,
        workers,
    )?
    .global;
    for variable in &variables[1..] {
        space_views.clear();
        space_views.push(*variable);
        space_views.extend_from_slice(condition);
        let h = run_entropy(
            &space_views,
            rows,
            BuildSpec::Renyi(config),
            OutputRequest::GlobalOnly,
            workers,
        )?
        .global;
        marginal_sum += h;
    }
    let mut joint_views = Vec::with_capacity(variables.len() + condition.len());
    joint_views.extend_from_slice(variables);
    joint_views.extend_from_slice(condition);
    let h_joint = run_entropy(
        &joint_views,
        rows,
        BuildSpec::Renyi(config),
        OutputRequest::GlobalOnly,
        workers,
    )?
    .global;
    let h_cond = run_entropy(
        condition,
        rows,
        BuildSpec::Renyi(config),
        OutputRequest::GlobalOnly,
        workers,
    )?
    .global;
    Ok(MeasureResult {
        global: marginal_sum - h_joint - h_cond,
        local: None,
    })
}

fn tsallis_mi_views(
    variables: &[ArrayView2<'_, f64>],
    rows: usize,
    config: &TsallisConfig,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    let mut marginal_sum = 0.0;
    for view in variables {
        let marginal = run_entropy(
            std::slice::from_ref(view),
            rows,
            BuildSpec::Tsallis(config),
            OutputRequest::GlobalOnly,
            workers,
        )?;
        marginal_sum += marginal.global;
    }
    let joint = run_entropy(
        variables,
        rows,
        BuildSpec::Tsallis(config),
        OutputRequest::GlobalOnly,
        workers,
    )?;
    Ok(MeasureResult {
        global: marginal_sum - joint.global,
        local: None,
    })
}

fn tsallis_cmi_views(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    rows: usize,
    config: &TsallisConfig,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    let Some(first) = variables.first() else {
        return Err(ExpfamError::TooFewVariables {
            minimum: 2,
            actual: 0,
        });
    };
    let mut space_views = Vec::with_capacity(1 + condition.len());
    space_views.push(*first);
    space_views.extend_from_slice(condition);
    let mut marginal_sum = run_entropy(
        &space_views,
        rows,
        BuildSpec::Tsallis(config),
        OutputRequest::GlobalOnly,
        workers,
    )?
    .global;
    for variable in &variables[1..] {
        space_views.clear();
        space_views.push(*variable);
        space_views.extend_from_slice(condition);
        let h = run_entropy(
            &space_views,
            rows,
            BuildSpec::Tsallis(config),
            OutputRequest::GlobalOnly,
            workers,
        )?
        .global;
        marginal_sum += h;
    }
    let mut joint_views = Vec::with_capacity(variables.len() + condition.len());
    joint_views.extend_from_slice(variables);
    joint_views.extend_from_slice(condition);
    let h_joint = run_entropy(
        &joint_views,
        rows,
        BuildSpec::Tsallis(config),
        OutputRequest::GlobalOnly,
        workers,
    )?
    .global;
    let h_cond = run_entropy(
        condition,
        rows,
        BuildSpec::Tsallis(config),
        OutputRequest::GlobalOnly,
        workers,
    )?
    .global;
    Ok(MeasureResult {
        global: marginal_sum - h_joint - h_cond,
        local: None,
    })
}

/// Rényi mutual information over two or more variable blocks (global only).
///
/// Uses the core entropy-summation formula `sum_j H_alpha(X_j) -
/// H_alpha(X_1, ..., X_m)` generalized to arbitrary `>= 2` variable blocks
/// (each combined density space must be at most [`MAX_DIMENSION`] columns).
/// Native noise (when enabled) is applied once at measure entry to the
/// variable blocks in order before any marginal or joint entropy is computed.
/// Local values are not implemented and [`OutputRequest::LocalAndGlobal`]
/// returns [`ExpfamError::LocalValuesUnsupported`].
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, fewer than
/// two or empty blocks, mismatched rows, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` sample bounds, invalid noise, or unsupported
/// local output.
pub fn renyi_mi(
    variables: &[ArrayView2<'_, f64>],
    config: &RenyiConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_blocks(variables, 2)?;
    validate_self_k(config.k, validated.rows)?;
    if output == OutputRequest::LocalAndGlobal {
        return Err(ExpfamError::LocalValuesUnsupported {
            measure: "Renyi mutual information",
        });
    }
    let rows = validated.rows;
    let clean = renyi_without_native_noise(config);
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let owned = noise.apply_to_blocks(variables)?;
            let views: Vec<ArrayView2<'_, f64>> = owned.iter().map(|block| block.view()).collect();
            renyi_mi_views(&views, rows, &clean, workers)
        }
        None => renyi_mi_views(variables, rows, &clean, workers),
    }
}

/// Rényi conditional mutual information over two or more data variable blocks
/// and one or more condition blocks (global only).
///
/// The conditioning blocks are concatenated in order into `Z`. For data
/// variables `X_1, ..., X_m` (`m >= 2`) the result is
/// `sum_i H_alpha(X_i, Z) - H_alpha(X_1, ..., X_m, Z) - H_alpha(Z)`, matching
/// the Python generalized CMI formula and reducing to `H_alpha(X, Z) +
/// H_alpha(Y, Z) - H_alpha(X, Y, Z) - H_alpha(Z)` for two data variables.
/// Native noise (when enabled) is applied once at measure entry to all data
/// variable blocks in order and then all condition blocks in order before any
/// entropy space is built. Local values are not implemented and
/// [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`].
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, fewer than
/// two data variable blocks, missing/empty condition blocks, mismatched rows,
/// non-finite values, combined joint dimension above [`MAX_DIMENSION`], invalid
/// `k` sample bounds, invalid noise, or unsupported local output.
pub fn renyi_cmi(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    config: &RenyiConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_generalized_cmi_layout(variables, condition)?;
    validate_self_k(config.k, validated.rows)?;
    if output == OutputRequest::LocalAndGlobal {
        return Err(ExpfamError::LocalValuesUnsupported {
            measure: "Renyi conditional mutual information",
        });
    }
    let rows = validated.rows;
    let clean = renyi_without_native_noise(config);
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let var_owned = noise.apply_to_blocks(variables)?;
            let cond_owned = noise.apply_to_blocks(condition)?;
            let var_views: Vec<ArrayView2<'_, f64>> =
                var_owned.iter().map(|block| block.view()).collect();
            let cond_views: Vec<ArrayView2<'_, f64>> =
                cond_owned.iter().map(|block| block.view()).collect();
            renyi_cmi_views(&var_views, &cond_views, rows, &clean, workers)
        }
        None => renyi_cmi_views(variables, condition, rows, &clean, workers),
    }
}

/// Tsallis mutual information over two or more variable blocks (global only).
///
/// Uses the core entropy-summation formula `sum_j H_q(X_j) - H_q(X_1, ...,
/// X_m)` generalized to arbitrary `>= 2` variable blocks (each combined density
/// space must be at most [`MAX_DIMENSION`] columns). For `q != 1`, `base` is
/// ignored and the natural base-independent value is returned, matching
/// [`TsallisConfig`]. Native noise (when enabled) is applied once at measure
/// entry to the variable blocks in order before any marginal or joint entropy
/// is computed. Local values are not implemented and
/// [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`].
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, fewer than
/// two or empty blocks, mismatched rows, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` sample bounds, invalid noise, or unsupported
/// local output.
pub fn tsallis_mi(
    variables: &[ArrayView2<'_, f64>],
    config: &TsallisConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_blocks(variables, 2)?;
    validate_self_k(config.k, validated.rows)?;
    if output == OutputRequest::LocalAndGlobal {
        return Err(ExpfamError::LocalValuesUnsupported {
            measure: "Tsallis mutual information",
        });
    }
    let rows = validated.rows;
    let clean = tsallis_without_native_noise(config);
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let owned = noise.apply_to_blocks(variables)?;
            let views: Vec<ArrayView2<'_, f64>> = owned.iter().map(|block| block.view()).collect();
            tsallis_mi_views(&views, rows, &clean, workers)
        }
        None => tsallis_mi_views(variables, rows, &clean, workers),
    }
}

/// Tsallis conditional mutual information over two or more data variable blocks
/// and one or more condition blocks (global only).
///
/// The conditioning blocks are concatenated in order into `Z`. For data
/// variables `X_1, ..., X_m` (`m >= 2`) the result is
/// `sum_i H_q(X_i, Z) - H_q(X_1, ..., X_m, Z) - H_q(Z)`, matching the Python
/// generalized CMI formula and reducing to `H_q(X, Z) + H_q(Y, Z) -
/// H_q(X, Y, Z) - H_q(Z)` for two data variables. For `q != 1`, `base` is
/// ignored and the natural base-independent value is returned, matching
/// [`TsallisConfig`]. Native noise (when enabled) is applied once at measure
/// entry to all data variable blocks in order and then all condition blocks in
/// order before any entropy space is built. Local values are not implemented
/// and [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`].
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, fewer than
/// two data variable blocks, missing/empty condition blocks, mismatched rows,
/// non-finite values, combined joint dimension above [`MAX_DIMENSION`], invalid
/// `k` sample bounds, invalid noise, or unsupported local output.
pub fn tsallis_cmi(
    variables: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    config: &TsallisConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_generalized_cmi_layout(variables, condition)?;
    validate_self_k(config.k, validated.rows)?;
    if output == OutputRequest::LocalAndGlobal {
        return Err(ExpfamError::LocalValuesUnsupported {
            measure: "Tsallis conditional mutual information",
        });
    }
    let rows = validated.rows;
    let clean = tsallis_without_native_noise(config);
    let mut noise = NoiseRng::new(&config.noise)?;
    match noise.as_mut() {
        Some(noise) => {
            let var_owned = noise.apply_to_blocks(variables)?;
            let cond_owned = noise.apply_to_blocks(condition)?;
            let var_views: Vec<ArrayView2<'_, f64>> =
                var_owned.iter().map(|block| block.view()).collect();
            let cond_views: Vec<ArrayView2<'_, f64>> =
                cond_owned.iter().map(|block| block.view()).collect();
            tsallis_cmi_views(&var_views, &cond_views, rows, &clean, workers)
        }
        None => tsallis_cmi_views(variables, condition, rows, &clean, workers),
    }
}

// ---------------------------------------------------------------------------
// Runtime TE/CTE public measure entry points
// ---------------------------------------------------------------------------

fn embed_with_optional_noise(
    source: &[ArrayView2<'_, f64>],
    dest: &[ArrayView2<'_, f64>],
    condition: Option<&[ArrayView2<'_, f64>]>,
    embedding: EmbeddingParams,
    layout: &ValidatedTeLayout,
    noise: &mut Option<NoiseRng>,
) -> Result<EmbeddedObservations, ExpfamError> {
    match noise.as_mut() {
        Some(noise) => {
            // Apply native noise once at measure entry, before embedding, in
            // source -> destination -> condition block and row/column order.
            let src_owned = noise.apply_to_blocks(source)?;
            let dst_owned = noise.apply_to_blocks(dest)?;
            let src_views: Vec<ArrayView2<'_, f64>> =
                src_owned.iter().map(|block| block.view()).collect();
            let dst_views: Vec<ArrayView2<'_, f64>> =
                dst_owned.iter().map(|block| block.view()).collect();
            match condition {
                Some(condition) => {
                    let cond_owned = noise.apply_to_blocks(condition)?;
                    let cond_views: Vec<ArrayView2<'_, f64>> =
                        cond_owned.iter().map(|block| block.view()).collect();
                    embed_observations(&src_views, &dst_views, Some(&cond_views), embedding, layout)
                }
                None => embed_observations(&src_views, &dst_views, None, embedding, layout),
            }
        }
        None => embed_observations(source, dest, condition, embedding, layout),
    }
}

fn ksg_without_native_noise(config: &KsgConfig) -> KsgConfig {
    let mut clean = config.clone();
    clean.noise = NoiseConfig::none();
    clean
}

fn rejected_local_values(measure: &'static str, output: OutputRequest) -> Result<(), ExpfamError> {
    match output {
        OutputRequest::GlobalOnly => Ok(()),
        OutputRequest::LocalAndGlobal => Err(ExpfamError::LocalValuesUnsupported { measure }),
    }
}

/// KSG transfer entropy `T_{X -> Y}` over source and destination variable
/// blocks with runtime histories and step size.
///
/// Each source/destination slice contains one or more blocks concatenated in
/// block order into that variable's columns. The runtime embedding matches the
/// core/Python oldest-first `te_observations` convention: `max_delay =
/// max(src_hist_len, dest_hist_len) * step_size`, base indices run from
/// `max_delay` in `step_size` steps, and the local output has
/// `S = ceil((n - max_delay) / step_size)` entries in base-index order. The
/// estimate equals the conditional mutual information `I(X_past; Y_future |
/// Y_past)` with the same KSG formula, type, metric, base and noise contract as
/// [`ksg_cmi`].
///
/// Native noise (when enabled) is applied once at measure entry before
/// embedding, in source-block order and then destination-block order. The
/// embedded estimator itself runs with zero noise.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows, non-finite values, invalid histories/step,
/// dimensions above [`MAX_DIMENSION`] in the embedded joint space, a maximum
/// delay not smaller than the row count, or invalid `k` sample bounds in the
/// embedded sample count.
pub fn ksg_te(
    source: &[ArrayView2<'_, f64>],
    dest: &[ArrayView2<'_, f64>],
    config: &KsgConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let embedding = embedding_params(
        config.src_hist_len,
        config.dest_hist_len,
        config.cond_hist_len,
        config.step_size,
    );
    let layout = validate_te_layout(source, dest, None, embedding)?;
    validate_self_k(config.k, layout.embedded_rows)?;
    validate_metric(config.metric)?;
    let mut noise = NoiseRng::new(&config.noise)?;
    let embedded = embed_with_optional_noise(source, dest, None, embedding, &layout, &mut noise)?;
    let variables = [embedded.src_history.view(), embedded.dest_future.view()];
    let condition = [embedded.dest_history.view()];
    let clean = ksg_without_native_noise(config);
    ksg_cmi(&variables, &condition, &clean, output, workers)
}

/// KSG conditional transfer entropy `T_{X -> Y | Z}` over source,
/// destination and condition variable blocks with runtime histories and step
/// size.
///
/// The condition slice must contain at least one non-empty block and is
/// concatenated in block order into the conditioning space. `max_delay =
/// max(src_hist_len, dest_hist_len, cond_hist_len) * step_size`. The runtime
/// embedding matches the core/Python oldest-first `cte_observations`
/// convention, and the estimate equals `I(X_past; Y_future | Y_past, Z_past)`
/// with the same KSG formula, type, metric, base and noise contract as
/// [`ksg_cmi`].
///
/// Native noise (when enabled) is applied once at measure entry before
/// embedding, in source-block, destination-block, then condition-block order.
/// The embedded estimator itself runs with zero noise.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks (including missing condition blocks), mismatched rows,
/// non-finite values, invalid histories/step, dimensions above
/// [`MAX_DIMENSION`] in the embedded joint space, a maximum delay not smaller
/// than the row count, or invalid `k` sample bounds in the embedded sample
/// count.
pub fn ksg_cte(
    source: &[ArrayView2<'_, f64>],
    dest: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    config: &KsgConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let embedding = embedding_params(
        config.src_hist_len,
        config.dest_hist_len,
        config.cond_hist_len,
        config.step_size,
    );
    let layout = validate_te_layout(source, dest, Some(condition), embedding)?;
    validate_self_k(config.k, layout.embedded_rows)?;
    validate_metric(config.metric)?;
    let mut noise = NoiseRng::new(&config.noise)?;
    let embedded = embed_with_optional_noise(
        source,
        dest,
        Some(condition),
        embedding,
        &layout,
        &mut noise,
    )?;
    let cond_embedded =
        embedded
            .cond_history
            .as_ref()
            .ok_or_else(|| ExpfamError::InvalidConfig {
                detail: "conditional transfer entropy is missing its condition embedding"
                    .to_string(),
            })?;
    let variables = [embedded.src_history.view(), embedded.dest_future.view()];
    let condition_blocks = [embedded.dest_history.view(), cond_embedded.view()];
    let clean = ksg_without_native_noise(config);
    ksg_cmi(&variables, &condition_blocks, &clean, output, workers)
}

/// Rényi transfer entropy `T_{X -> Y}` over source and destination variable
/// blocks with runtime histories and step size (global only).
///
/// Embedding follows the oldest-first `te_observations` convention with
/// `max_delay = max(src_hist_len, dest_hist_len) * step_size` and embedded
/// length `S = ceil((n - max_delay) / step_size)`. The value is the Rényi CMI
/// combination `H_alpha(X_past, Y_past) + H_alpha(Y_future, Y_past) -
/// H_alpha(X_past, Y_future, Y_past) - H_alpha(Y_past)`. Local values are not
/// implemented. [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`].
///
/// Native noise (when enabled) is applied once at measure entry before
/// embedding, in source-block order and then destination-block order. The
/// embedded CMI runs with a clean zero-noise config.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows, non-finite values, invalid histories/step,
/// dimensions above [`MAX_DIMENSION`] in the embedded joint space, a maximum
/// delay not smaller than the row count, invalid `k` sample bounds, invalid
/// noise, or unsupported local output.
pub fn renyi_te(
    source: &[ArrayView2<'_, f64>],
    dest: &[ArrayView2<'_, f64>],
    config: &RenyiConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let embedding = embedding_params(
        config.src_hist_len,
        config.dest_hist_len,
        config.cond_hist_len,
        config.step_size,
    );
    let layout = validate_te_layout(source, dest, None, embedding)?;
    validate_self_k(config.k, layout.embedded_rows)?;
    rejected_local_values("Renyi transfer entropy", output)?;
    let mut noise = NoiseRng::new(&config.noise)?;
    let embedded = embed_with_optional_noise(source, dest, None, embedding, &layout, &mut noise)?;
    let variables = [embedded.src_history.view(), embedded.dest_future.view()];
    let condition = [embedded.dest_history.view()];
    let clean = renyi_without_native_noise(config);
    renyi_cmi(
        &variables,
        &condition,
        &clean,
        OutputRequest::GlobalOnly,
        workers,
    )
}

/// Rényi conditional transfer entropy `T_{X -> Y | Z}` over source,
/// destination and condition variable blocks with runtime histories and step
/// size (global only).
///
/// The condition slice must contain at least one non-empty block and is
/// concatenated in block order. `max_delay = max(src_hist_len, dest_hist_len,
/// cond_hist_len) * step_size`. The value is the Rényi CMI combination over
/// the embedded spaces (oldest-first ordering). Local values are not
/// implemented. [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`].
///
/// Native noise (when enabled) is applied once at measure entry before
/// embedding, in source-block, destination-block, then condition-block order.
/// The embedded CMI runs with a clean zero-noise config.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks (including missing condition blocks), mismatched rows,
/// non-finite values, invalid histories/step, dimensions above
/// [`MAX_DIMENSION`] in the embedded joint space, a maximum delay not smaller
/// than the row count, invalid `k` sample bounds, invalid noise, or
/// unsupported local output.
pub fn renyi_cte(
    source: &[ArrayView2<'_, f64>],
    dest: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    config: &RenyiConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let embedding = embedding_params(
        config.src_hist_len,
        config.dest_hist_len,
        config.cond_hist_len,
        config.step_size,
    );
    let layout = validate_te_layout(source, dest, Some(condition), embedding)?;
    validate_self_k(config.k, layout.embedded_rows)?;
    rejected_local_values("Renyi conditional transfer entropy", output)?;
    let mut noise = NoiseRng::new(&config.noise)?;
    let embedded = embed_with_optional_noise(
        source,
        dest,
        Some(condition),
        embedding,
        &layout,
        &mut noise,
    )?;
    let cond_embedded =
        embedded
            .cond_history
            .as_ref()
            .ok_or_else(|| ExpfamError::InvalidConfig {
                detail: "conditional transfer entropy is missing its condition embedding"
                    .to_string(),
            })?;
    let variables = [embedded.src_history.view(), embedded.dest_future.view()];
    let condition_blocks = [embedded.dest_history.view(), cond_embedded.view()];
    let clean = renyi_without_native_noise(config);
    renyi_cmi(
        &variables,
        &condition_blocks,
        &clean,
        OutputRequest::GlobalOnly,
        workers,
    )
}

/// Tsallis transfer entropy `T_{X -> Y}` over source and destination variable
/// blocks with runtime histories and step size (global only).
///
/// Embedding follows the oldest-first `te_observations` convention with
/// `max_delay = max(src_hist_len, dest_hist_len) * step_size` and embedded
/// length `S = ceil((n - max_delay) / step_size)`. The value is the Tsallis
/// CMI combination `H_q(X_past, Y_past) + H_q(Y_future, Y_past) -
/// H_q(X_past, Y_future, Y_past) - H_q(Y_past)`. For `q != 1`, `base` is
/// ignored and the natural base-independent value is returned, matching
/// [`TsallisConfig`]. Local values are not implemented.
/// [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`].
///
/// Native noise (when enabled) is applied once at measure entry before
/// embedding, in source-block order and then destination-block order. The
/// embedded CMI runs with a clean zero-noise config.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows, non-finite values, invalid histories/step,
/// dimensions above [`MAX_DIMENSION`] in the embedded joint space, a maximum
/// delay not smaller than the row count, invalid `k` sample bounds, invalid
/// noise, or unsupported local output.
pub fn tsallis_te(
    source: &[ArrayView2<'_, f64>],
    dest: &[ArrayView2<'_, f64>],
    config: &TsallisConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let embedding = embedding_params(
        config.src_hist_len,
        config.dest_hist_len,
        config.cond_hist_len,
        config.step_size,
    );
    let layout = validate_te_layout(source, dest, None, embedding)?;
    validate_self_k(config.k, layout.embedded_rows)?;
    rejected_local_values("Tsallis transfer entropy", output)?;
    let mut noise = NoiseRng::new(&config.noise)?;
    let embedded = embed_with_optional_noise(source, dest, None, embedding, &layout, &mut noise)?;
    let variables = [embedded.src_history.view(), embedded.dest_future.view()];
    let condition = [embedded.dest_history.view()];
    let clean = tsallis_without_native_noise(config);
    tsallis_cmi(
        &variables,
        &condition,
        &clean,
        OutputRequest::GlobalOnly,
        workers,
    )
}

/// Tsallis conditional transfer entropy `T_{X -> Y | Z}` over source,
/// destination and condition variable blocks with runtime histories and step
/// size (global only).
///
/// The condition slice must contain at least one non-empty block and is
/// concatenated in block order. `max_delay = max(src_hist_len, dest_hist_len,
/// cond_hist_len) * step_size`. The value is the Tsallis CMI combination over
/// the embedded spaces (oldest-first ordering). For `q != 1`, `base` is
/// ignored and the natural base-independent value is returned. Local values
/// are not implemented. [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`].
///
/// Native noise (when enabled) is applied once at measure entry before
/// embedding, in source-block, destination-block, then condition-block order.
/// The embedded CMI runs with a clean zero-noise config.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks (including missing condition blocks), mismatched rows,
/// non-finite values, invalid histories/step, dimensions above
/// [`MAX_DIMENSION`] in the embedded joint space, a maximum delay not smaller
/// than the row count, invalid `k` sample bounds, invalid noise, or
/// unsupported local output.
pub fn tsallis_cte(
    source: &[ArrayView2<'_, f64>],
    dest: &[ArrayView2<'_, f64>],
    condition: &[ArrayView2<'_, f64>],
    config: &TsallisConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, ExpfamError> {
    config.validate()?;
    workers.validate()?;
    let embedding = embedding_params(
        config.src_hist_len,
        config.dest_hist_len,
        config.cond_hist_len,
        config.step_size,
    );
    let layout = validate_te_layout(source, dest, Some(condition), embedding)?;
    validate_self_k(config.k, layout.embedded_rows)?;
    rejected_local_values("Tsallis conditional transfer entropy", output)?;
    let mut noise = NoiseRng::new(&config.noise)?;
    let embedded = embed_with_optional_noise(
        source,
        dest,
        Some(condition),
        embedding,
        &layout,
        &mut noise,
    )?;
    let cond_embedded =
        embedded
            .cond_history
            .as_ref()
            .ok_or_else(|| ExpfamError::InvalidConfig {
                detail: "conditional transfer entropy is missing its condition embedding"
                    .to_string(),
            })?;
    let variables = [embedded.src_history.view(), embedded.dest_future.view()];
    let condition_blocks = [embedded.dest_history.view(), cond_embedded.view()];
    let clean = tsallis_without_native_noise(config);
    tsallis_cmi(
        &variables,
        &condition_blocks,
        &clean,
        OutputRequest::GlobalOnly,
        workers,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation_rejects_invalid_parameters() {
        assert!(matches!(
            KlConfig::new(0),
            Err(ExpfamError::InvalidK { k: 0 })
        ));
        assert!(matches!(
            RenyiConfig::new(2, 0.0),
            Err(ExpfamError::InvalidAlpha { alpha }) if alpha == 0.0
        ));
        assert!(matches!(
            RenyiConfig::new(2, f64::NAN),
            Err(ExpfamError::InvalidAlpha { .. })
        ));
        assert!(matches!(
            TsallisConfig::new(2, -1.0),
            Err(ExpfamError::InvalidQ { q }) if q == -1.0
        ));
        assert!(matches!(
            KlConfig::new(2).unwrap().with_base(1.0),
            Err(ExpfamError::InvalidBase { base }) if base == 1.0
        ));
        assert!(matches!(
            KlConfig::new(2).unwrap().with_noise(-1.0, None),
            Err(ExpfamError::InvalidNoise { .. })
        ));
        assert!(matches!(
            KlConfig::new(2).unwrap().with_minkowski_p(0.5),
            Err(ExpfamError::InvalidMetric { p }) if p == 0.5
        ));
        assert_eq!(
            KlConfig::new(2)
                .unwrap()
                .with_minkowski_p(f64::INFINITY)
                .unwrap()
                .metric,
            MinkowskiP::INF
        );
        // Tsallis q != 1 ignores base validation.
        assert!(TsallisConfig::new(2, 0.5).unwrap().with_base(1.0).is_ok());
        assert!(matches!(
            TsallisConfig::new(2, 1.0).unwrap().with_base(0.0),
            Err(ExpfamError::InvalidBase { .. })
        ));
    }

    #[test]
    fn ksg_config_defaults_validation_and_aliases() {
        let config = KsgConfig::new(3).unwrap();
        assert_eq!(config.k, 3);
        assert_eq!(config.ksg_type, KsgType::Type1);
        assert_eq!(config.base, std::f64::consts::E);
        assert_eq!(config.metric, MinkowskiP::INF);
        assert_eq!(config.noise, NoiseConfig::none());
        assert!(!config.force_cpu);
        assert_eq!(config, KsgMiConfig::new(3).unwrap());
        assert_eq!(config, KsgCmiConfig::new(3).unwrap());
        assert_eq!(RenyiMiConfig::new(3, 0.5).unwrap().k, 3);
        assert_eq!(RenyiCmiConfig::new(3, 0.5).unwrap().k, 3);
        assert_eq!(TsallisMiConfig::new(3, 0.5).unwrap().k, 3);
        assert_eq!(TsallisCmiConfig::new(3, 0.5).unwrap().k, 3);

        assert!(matches!(
            KsgConfig::new(0),
            Err(ExpfamError::InvalidK { k: 0 })
        ));
        assert!(matches!(
            KsgConfig::new(2).unwrap().with_base(1.0),
            Err(ExpfamError::InvalidBase { .. })
        ));
        assert!(matches!(
            KsgConfig::new(2).unwrap().with_noise(-1.0, None),
            Err(ExpfamError::InvalidNoise { .. })
        ));
        assert!(matches!(
            KsgConfig::new(2).unwrap().with_minkowski_p(0.5),
            Err(ExpfamError::InvalidMetric { .. })
        ));
        assert_eq!(
            KsgConfig::new(2)
                .unwrap()
                .with_minkowski_p(f64::INFINITY)
                .unwrap()
                .metric,
            MinkowskiP::INF
        );
    }

    #[test]
    fn with_metric_canonicalizes_inf_and_rejects_corrupted_states() {
        let infinite = MinkowskiP::invalid_for_test(f64::INFINITY);
        assert_eq!(
            KlConfig::new(2)
                .unwrap()
                .with_metric(infinite)
                .unwrap()
                .metric,
            MinkowskiP::INF
        );
        assert_eq!(
            RenyiConfig::new(2, 0.5)
                .unwrap()
                .with_metric(infinite)
                .unwrap()
                .metric,
            MinkowskiP::INF
        );
        assert_eq!(
            TsallisConfig::new(2, 0.5)
                .unwrap()
                .with_metric(infinite)
                .unwrap()
                .metric,
            MinkowskiP::INF
        );
        assert_eq!(
            KsgConfig::new(2)
                .unwrap()
                .with_metric(infinite)
                .unwrap()
                .metric,
            MinkowskiP::INF
        );
        for p in [f64::NAN, 0.0, 0.5, -1.0, f64::NEG_INFINITY] {
            let invalid = MinkowskiP::invalid_for_test(p);
            assert!(matches!(
                KlConfig::new(2).unwrap().with_metric(invalid),
                Err(ExpfamError::InvalidMetric { .. })
            ));
            assert!(matches!(
                RenyiConfig::new(2, 0.5).unwrap().with_metric(invalid),
                Err(ExpfamError::InvalidMetric { .. })
            ));
            assert!(matches!(
                TsallisConfig::new(2, 0.5).unwrap().with_metric(invalid),
                Err(ExpfamError::InvalidMetric { .. })
            ));
            assert!(matches!(
                KsgConfig::new(2).unwrap().with_metric(invalid),
                Err(ExpfamError::InvalidMetric { .. })
            ));
        }
    }

    #[test]
    fn const_engines_propagate_force_cpu_metric_and_zero_noise() {
        let data = ndarray::array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]];
        let plan = ColumnPlan::from_views(&[data.view()], data.nrows());
        let kl = KlConfig::new(2)
            .unwrap()
            .with_metric(MinkowskiP::invalid_for_test(f64::INFINITY))
            .unwrap()
            .with_noise(0.25, Some(9))
            .unwrap()
            .with_force_cpu(true);
        let space = build_const_space::<2>(&plan, BuildSpec::Kl(&kl)).unwrap();
        match &space.engine {
            ConstEngine::Kl(est) => {
                assert!(est.force_cpu);
                assert_eq!(est.metric, MinkowskiP::INF);
                assert_eq!(est.noise_level, 0.0);
            }
            _ => panic!("expected KL space"),
        }

        let renyi = RenyiConfig::new(2, 0.5).unwrap().with_force_cpu(true);
        let space = build_const_space::<2>(&plan, BuildSpec::Renyi(&renyi)).unwrap();
        match &space.engine {
            ConstEngine::Renyi(est) => {
                assert!(est.force_cpu);
                assert_eq!(est.metric, MinkowskiP::TWO);
                assert_eq!(est.noise_level, 0.0);
            }
            _ => panic!("expected Renyi space"),
        }

        let tsallis = TsallisConfig::new(2, 1.5).unwrap().with_force_cpu(true);
        let space = build_const_space::<2>(&plan, BuildSpec::Tsallis(&tsallis)).unwrap();
        match &space.engine {
            ConstEngine::Tsallis(est) => {
                assert!(est.force_cpu);
                assert_eq!(est.metric, MinkowskiP::TWO);
                assert_eq!(est.noise_level, 0.0);
            }
            _ => panic!("expected Tsallis space"),
        }

        let default_kl = KlConfig::new(2).unwrap();
        let space = build_const_space::<2>(&plan, BuildSpec::Kl(&default_kl)).unwrap();
        match &space.engine {
            ConstEngine::Kl(est) => assert!(!est.force_cpu),
            _ => panic!("expected KL space"),
        }
    }

    #[test]
    fn mi_cmi_config_aliases_preserve_force_cpu_for_subengines() {
        let data = ndarray::array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]];
        let plan = ColumnPlan::from_views(&[data.view()], data.nrows());

        let renyi_mi = RenyiMiConfig::new(2, 0.5).unwrap().with_force_cpu(true);
        let renyi_cmi = RenyiCmiConfig::new(2, 0.5).unwrap().with_force_cpu(true);
        for config in [&renyi_mi, &renyi_cmi] {
            assert!(config.force_cpu);
            let space = build_const_space::<2>(&plan, BuildSpec::Renyi(config)).unwrap();
            match &space.engine {
                ConstEngine::Renyi(est) => assert!(est.force_cpu),
                _ => panic!("expected Renyi space"),
            }
        }

        let tsallis_mi = TsallisMiConfig::new(2, 0.5).unwrap().with_force_cpu(true);
        let tsallis_cmi = TsallisCmiConfig::new(2, 0.5).unwrap().with_force_cpu(true);
        for config in [&tsallis_mi, &tsallis_cmi] {
            assert!(config.force_cpu);
            let space = build_const_space::<2>(&plan, BuildSpec::Tsallis(config)).unwrap();
            match &space.engine {
                ConstEngine::Tsallis(est) => assert!(est.force_cpu),
                _ => panic!("expected Tsallis space"),
            }
        }

        assert!(KsgMiConfig::new(2).unwrap().with_force_cpu(true).force_cpu);
        assert!(KsgCmiConfig::new(2).unwrap().with_force_cpu(true).force_cpu);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn worker_policy_scoped_pools_are_cached_and_serial_is_one_thread() {
        use std::sync::Arc;

        let serial_threads =
            run_worker_policy(WorkerPolicy::Serial, || Ok(rayon::current_num_threads())).unwrap();
        assert_eq!(serial_threads, 1, "Serial must force a one-thread pool");
        let threads_one = run_worker_policy(WorkerPolicy::Threads(1), || {
            Ok::<usize, ExpfamError>(rayon::current_num_threads())
        })
        .unwrap();
        assert_eq!(threads_one, 1, "Threads(1) must behave as serial");
        let threads_two = run_worker_policy(WorkerPolicy::Threads(2), || {
            Ok::<usize, ExpfamError>(rayon::current_num_threads())
        })
        .unwrap();
        assert_eq!(threads_two, 2, "Threads(2) must run on a two-thread pool");

        let pool_a = scoped_pool(2).unwrap();
        let pool_b = scoped_pool(2).unwrap();
        assert!(Arc::ptr_eq(&pool_a, &pool_b), "scoped pools must be cached");
        let pool_1a = scoped_pool(1).unwrap();
        let pool_1b = scoped_pool(1).unwrap();
        assert!(
            Arc::ptr_eq(&pool_1a, &pool_1b),
            "one-thread scoped pool must be cached"
        );
        assert!(
            !Arc::ptr_eq(&pool_a, &pool_1a),
            "different worker counts must use different cached pools"
        );
    }

    #[test]
    fn worker_policy_and_noise_validation() {
        assert_eq!(
            WorkerPolicy::from_requested(None).unwrap(),
            WorkerPolicy::Default
        );
        assert_eq!(
            WorkerPolicy::from_requested(Some(1)).unwrap(),
            WorkerPolicy::Serial
        );
        assert_eq!(
            WorkerPolicy::from_requested(Some(3)).unwrap(),
            WorkerPolicy::Threads(3)
        );
        assert!(matches!(
            WorkerPolicy::from_requested(Some(0)),
            Err(ExpfamError::InvalidWorkers { workers: 0 })
        ));
        assert_eq!(NoiseConfig::none().level, 0.0);
        assert!(NoiseConfig::seeded(0.0, 7).unwrap().seed == Some(7));
        assert!(matches!(
            NoiseConfig::new(f64::INFINITY, None),
            Err(ExpfamError::InvalidNoise { .. })
        ));
    }

    #[test]
    fn column_plan_builds_points_for_strided_views() {
        let data = ndarray::array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let view = data.slice(ndarray::s![.., ..;2]);
        let plan = ColumnPlan::from_views(&[view], 2);
        let points = plan.build_points::<2>().unwrap();
        assert_eq!(points, vec![[1.0, 3.0], [4.0, 6.0]]);
    }
}
