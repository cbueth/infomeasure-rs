// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Runtime-dimensional exponential-family entropy API
//!
//! Enabled by the off-by-default `expfam-runtime` Cargo feature so core
//! consumers do not compile the 32 const-K runtime dispatch monomorphizations.
//!
//! This module is the additive, runtime-dimensional entry point for the
//! exponential-family entropy and cross-entropy estimators:
//!
//! - Kozachenko-Leonenko: [`kl_entropy`] (global and local) and
//!   [`kl_cross_entropy`] (global only);
//! - Rényi: [`renyi_entropy`] and [`renyi_cross_entropy`] (global only);
//! - Tsallis: [`tsallis_entropy`] and [`tsallis_cross_entropy`] (global only).
//!
//! Inputs are borrowed `ArrayView2<'_, f64>` blocks (rows = samples,
//! columns = dimensions). A single view is a simple entropy/cross-entropy
//! input; several views are concatenated in block order into one joint density
//! space. Each density space's runtime dimension `K = 1..=32` is dispatched
//! **once** through the single shared const-K match to a type-erased runtime
//! space handle, which reuses the existing const-generic
//! [`KozachenkoLeonenkoEntropy`](crate::estimators::approaches::expfam::kozachenko_leonenko::KozachenkoLeonenkoEntropy),
//! [`RenyiEntropy`](crate::estimators::approaches::expfam::renyi::RenyiEntropy) and
//! [`TsallisEntropy`](crate::estimators::approaches::expfam::tsallis::TsallisEntropy)
//! estimators and their formulas. No Python/PyO3 dependency is involved.
//!
//! ## Metrics, base scaling and values
//!
//! Metrics use the validated
//! [`MinkowskiP`](crate::estimators::approaches::common_nd::metric::MinkowskiP)
//! selector (`p = 1`, `2`, `3`,
//! `+inf`, or any finite `p >= 1`). The defaults match the const-generic
//! estimators: Chebyshev (`p = +inf`) for KL and Euclidean (`p = 2`) for
//! Rényi/Tsallis. Metrics other than `p = 2`/`+inf` always run on the CPU.
//!
//! For valid inputs and sample bounds, values follow the core/Python formulas
//! exactly, including base scaling:
//!
//! - KL entropy/local/cross values are divided by `ln(base)`; `base` must be
//!   finite, positive and not `1`.
//! - Rényi values use `ln(base)` in every branch; `base` must be finite,
//!   positive and not `1`.
//! - Tsallis with `q == 1` is the Shannon branch and uses `ln(base)`; `base`
//!   must be finite, positive and not `1`. Tsallis with `q != 1` is
//!   base-independent: `base` is ignored (and not validated), and the natural
//!   value `(I_q - 1) / (1 - q)` is returned.
//!
//! Invalid-sample edge behavior is intentionally stricter than the const
//! wrappers: empty data, `k >= N` self-queries, `k > len(Q)` cross queries and
//! non-finite input are rejected up front with structured [`ExpfamError`]
//! values, whereas some const/Python paths return `NaN`/`+inf` or panic. Valid
//! inputs retain the exact core/Python local conventions.
//!
//! Local values are returned in input row order for KL entropy only. Rényi and
//! Tsallis are global-only, and cross-entropy never returns locals; requesting
//! unsupported locals returns [`ExpfamError::LocalValuesUnsupported`].
//!
//! ## Noise policy (KL)
//!
//! KL measures take a [`NoiseConfig`] with a non-negative finite level and an
//! optional scalar seed. When the level is zero (the default, and the required
//! setting when Python pre-generates noise), no native noise is added. When the
//! level is positive, Gaussian noise is added once per input coordinate at
//! measure entry — before concatenation/embedding and before neighbor search —
//! using a deterministic native RNG seeded from the optional scalar seed. A
//! seeded call is reproducible bit-for-bit; without a seed a fresh system RNG
//! is used. Rényi/Tsallis have no noise parameter, matching the Python surface.
//!
//! RNG sequences for native nonzero noise are intentionally not expected to
//! match NumPy bit-for-bit; statistical parity remains Python-owned.
//!
//! ## Validation and errors
//!
//! Runtime entry points validate configuration, worker policy, block counts,
//! row/column shapes, finite values, dimensions (`1..=32`), sample bounds for
//! `k`, base scaling, parameter domains, noise and metric selection up front,
//! and return structured [`ExpfamError`] values. Invalid user input never
//! panics or asserts. Constant/duplicate data is valid and follows the core
//! zero-distance semantics; `N = 1` self-queries fail with
//! [`ExpfamError::InsufficientSelfSamples`] because no neighbor exists.
//!
//! ## Worker policy and GPU eligibility
//!
//! `force_cpu` is propagated to every estimator in a density space (and to
//! both P and Q in cross-entropy), preserving the existing GPU size/dimension
//! gates and metric eligibility (`p = 2` or `+inf` only). [`WorkerPolicy`]
//! mirrors the kernel runtime API: `Default` uses the global environment,
//! `Serial` installs a cached single-thread scoped pool, and `Threads(n)`
//! installs a cached `n`-thread scoped pool; feature-off builds run serially.
//! Note that the current KL/Rényi/Tsallis entropy/cross paths execute their
//! kNN queries serially even when the `parallel` feature is enabled; the
//! worker policy is the shared foundation for the future query-parallel KSG
//! metric/counting paths.
//!
//! TE/CTE embedding, KSG MI/CMI/TE/CTE and KSG metric-counting entry points are
//! intentionally left to later slices; the shared column-plan, validation,
//! worker and error types here are the foundation for them.

use super::kozachenko_leonenko::KozachenkoLeonenkoEntropy;
use super::renyi::RenyiEntropy;
use super::tsallis::TsallisEntropy;
use super::utils::KsgType;
use crate::estimators::approaches::common_nd::dataset::NdDataset;
use crate::estimators::approaches::common_nd::metric::MinkowskiP;
use crate::estimators::traits::{CrossEntropy, GlobalValue, LocalValues};
use core::fmt;
use ndarray::{Array1, Array2, ArrayView2};
use rand::rngs::SmallRng;
use rand::{SeedableRng, thread_rng};
use rand_distr::{Distribution, Normal};
use std::any::Any;

/// Maximum runtime density-space dimension supported by the shared const-K
/// dispatcher.
pub const MAX_DIMENSION: usize = 32;

/// Requested output shape for entropy/joint-entropy runtime measures.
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
            Self::InvalidConfig { detail } => {
                write!(f, "invalid expfam runtime configuration: {detail}")
            }
        }
    }
}

impl std::error::Error for ExpfamError {}

/// Native Gaussian noise configuration for KL runtime measures.
///
/// `level == 0.0` disables native noise entirely (the default). A positive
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
    /// Bypass the GPU kNN tier even when the `gpu` feature is enabled.
    pub force_cpu: bool,
}

impl RenyiConfig {
    /// Create a validated Rényi configuration with core defaults (natural log,
    /// Euclidean metric, GPU eligible).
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
            force_cpu: false,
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

    /// Set whether to bypass the GPU kNN tier.
    pub fn with_force_cpu(mut self, force_cpu: bool) -> Self {
        self.force_cpu = force_cpu;
        self
    }

    /// Validate all configuration fields.
    ///
    /// # Errors
    ///
    /// Returns a structured error for invalid `k`, `alpha`, base or metric.
    pub fn validate(&self) -> Result<(), ExpfamError> {
        validate_k(self.k)?;
        validate_alpha(self.alpha)?;
        validate_base(self.base)?;
        validate_metric(self.metric)?;
        Ok(())
    }
}

/// Validated configuration for Tsallis runtime measures.
///
/// For `q != 1`, `base` is ignored and not validated (matching the core/Python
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
    /// Bypass the GPU kNN tier even when the `gpu` feature is enabled.
    pub force_cpu: bool,
}

impl TsallisConfig {
    /// Create a validated Tsallis configuration with core defaults (natural
    /// log, Euclidean metric, GPU eligible).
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
            force_cpu: false,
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

    /// Set whether to bypass the GPU kNN tier.
    pub fn with_force_cpu(mut self, force_cpu: bool) -> Self {
        self.force_cpu = force_cpu;
        self
    }

    /// Validate all configuration fields, with branch-dependent base checking.
    ///
    /// # Errors
    ///
    /// Returns a structured error for invalid `k`, `q`, metric, or (only when
    /// `q == 1.0`) base.
    pub fn validate(&self) -> Result<(), ExpfamError> {
        validate_k(self.k)?;
        validate_q(self.q)?;
        if self.q == 1.0 {
            validate_base(self.base)?;
        }
        validate_metric(self.metric)?;
        Ok(())
    }
}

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
    if cols > MAX_DIMENSION {
        return Err(ExpfamError::UnsupportedDimension { dimension: cols });
    }
    Ok(ValidatedBlocks { rows, cols })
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
/// [`ExpfamError::LocalValuesUnsupported`].
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` sample bounds, or unsupported local output.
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
    let plan = ColumnPlan::from_views(variables, validated.rows);
    let space = build_space(&plan, BuildSpec::Renyi(config))?;
    space.entropy(output, workers)
}

/// Rényi cross-entropy `H_alpha(P || Q)` over variable blocks (global only).
///
/// P blocks are query points and may have a different row count from the Q
/// reference blocks; both must have the same total column count and non-empty
/// rows, and `k <= len(Q)` is required. The result is global only (`local` is
/// always `None`).
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows/columns, non-finite values, dimensions above
/// [`MAX_DIMENSION`], or invalid `k` reference bounds.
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
    run_cross_entropy(
        p_variables,
        q_variables,
        p_valid.rows,
        q_valid.rows,
        BuildSpec::Renyi(config),
        workers,
    )
}

/// Tsallis entropy / joint entropy over one or more variable blocks.
///
/// Global-only; local values are not implemented (matching the core/Python
/// Tsallis estimator) and [`OutputRequest::LocalAndGlobal`] returns
/// [`ExpfamError::LocalValuesUnsupported`]. For `q != 1`, `config.base` is
/// ignored and the natural base-independent value is returned.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows, non-finite values, dimensions above
/// [`MAX_DIMENSION`], invalid `k` sample bounds, or unsupported local output.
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
    let plan = ColumnPlan::from_views(variables, validated.rows);
    let space = build_space(&plan, BuildSpec::Tsallis(config))?;
    space.entropy(output, workers)
}

/// Tsallis cross-entropy `H_q(P || Q)` over variable blocks (global only).
///
/// P blocks are query points and may have a different row count from the Q
/// reference blocks; both must have the same total column count and non-empty
/// rows, and `k <= len(Q)` is required. The result is global only (`local` is
/// always `None`). For `q != 1`, `config.base` is ignored and the natural
/// base-independent value is returned.
///
/// # Errors
///
/// Returns structured [`ExpfamError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows/columns, non-finite values, dimensions above
/// [`MAX_DIMENSION`], or invalid `k` reference bounds.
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
    run_cross_entropy(
        p_variables,
        q_variables,
        p_valid.rows,
        q_valid.rows,
        BuildSpec::Tsallis(config),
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
