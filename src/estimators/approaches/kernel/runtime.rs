// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Runtime-dimensional dedicated kernel API
//!
//! Enabled by the off-by-default `kernel-runtime` Cargo feature so core
//! consumers do not compile the 32 const-K runtime dispatch monomorphizations.
//!
//! This module is the additive, runtime-dimensional entry point for kernel
//! measures (entropy, joint entropy, cross-entropy, MI, CMI, TE, CTE). It keeps
//! the const-generic [`KernelEntropy<K>`] engine as the hot density/tree/
//! covariance implementation, but dispatches each density space's runtime
//! dimension **once** through a single shared `K = 1..=32` match to a
//! type-erased runtime-space handle. Measure formulas and dynamic TE/CTE
//! embedding are ordinary non-generic Rust loops over density arrays, so there
//! is no per-measure, per-arity or per-history monomorphisation: only the
//! shared 32 const-K primitive instantiations are compiled.
//!
//! ## Inputs and embedding
//!
//! Variables and conditions are borrowed `ArrayView2<'_, f64>` blocks. Inputs
//! are validated (non-empty rows/columns, matching row counts, finite values)
//! before any estimator is built; no `Array2` concatenation or embedding
//! matrix is allocated. Each density space is materialised directly into the
//! const-K engine's `Vec<[f64; K]>` from a runtime column plan referencing the
//! caller's views.
//!
//! TE/CTE embedding matches Python's `te_observations`/`cte_observations`
//! exactly:
//!
//! - `max_delay = max(histories) * step`, with `max_delay < n`;
//! - output rows have base indices `max_delay, max_delay + step, ...`
//!   (`ceil((n - max_delay) / step)` rows);
//! - every history column block is **oldest-first**, with multivariate columns
//!   flattened lag-major (`[lag_0_dim_0..lag_0_dim_d, lag_1_dim_0..]`);
//! - TE space column orders are `[xp, yp, yf]`, `[yp, yf]`, `[xp, yp]`, `[yp]`;
//! - CTE space column orders are `[xp, yp, yf, zp]`, `[yp, zp]`,
//!   `[xp, yp, zp]`, `[yp, yf, zp]`.
//!
//! `prop_time`/offset and statistical resampling stay binding/Python-side
//! preprocessing.
//!
//! ## Natural-log formulas and edge semantics
//!
//! All values are natural-log/nats. Base conversion, scaling, warnings and
//! lazy protocol handling live in the binding.
//!
//! - **Entropy / joint entropy:** local `-ln(d)` for `d > 0`, otherwise `0`
//!   (zero density and NaN local contribution both become `0`, matching the
//!   Python reference). Global is the mean of natural locals.
//! - **Cross-entropy:** only the Q distribution is modelled; P points are
//!   queries (`P` may have a different row count, equal total columns).
//!   `-sum(ln(q) for q > 0) / n_P`; zero-density P rows contribute `0` to the
//!   log sum but remain in the denominator. No locals.
//! - **MI:** arbitrary `>= 2` variables, multivariate blocks allowed:
//!   `ln(p_joint / prod_i p_i)` with no zero/inf/nan sanitisation.
//! - **CMI:** arbitrary `>= 2` data values and `>= 1` condition blocks (blocks
//!   may be multivariate): `ln((p_all_z * p_z) / prod_i p_i_z)` with no
//!   sanitisation. This is the generalised Python/WP2 column-block formula.
//! - **TE / CTE:** the Python ratio formula, followed by mapping non-finite
//!   (`inf`/`nan`) local logs to `0`.
//!
//! Global values are `sum(locals in row order) / n`. This is the natural-log
//! mean order expected by the shared output layer; summation reduction may
//! differ from NumPy's pairwise summation by a few ulps (documented tolerance
//! in parity tests: ~`1e-10` relative / absolute, tighter where box arithmetic
//! is exact).
//!
//! ## Worker policy
//!
//! - [`WorkerPolicy::Default`] leaves CPU parallelism to the caller/global
//!   Rayon pool (or the serial build when the `parallel` feature is off).
//! - [`WorkerPolicy::Serial`] forces serial CPU density evaluation even when
//!   the global Rayon pool has multiple threads. With the `parallel` feature
//!   it installs the density call in a cached 1-thread scoped pool, so the
//!   existing parallel loops see `current_num_threads() == 1` and take their
//!   sequential path without touching the global pool.
//! - [`WorkerPolicy::Threads`] (`n >= 1`) uses a cached scoped Rayon pool
//!   of `n` threads. When the `parallel` feature is disabled it is accepted
//!   and runs with the serial CPU path (or GPU if eligible), documented
//!   defined behavior for feature-off builds.
//! - GPU gating and `KernelConfig::force_cpu` are preserved because spaces
//!   still evaluate through [`KernelEntropy`]'s density methods.
//!
//! ## Validation and errors
//!
//! Runtime entry points validate configuration, worker policy, block counts,
//! shapes, row counts, finite values, dimensions (`1..=32`), Gaussian rank and
//! embedding histories up front and return structured [`KernelError`] values.
//! Invalid user input never panics and never produces deferred NaN results.

use super::{KernelEntropy, KernelError};
use ndarray::{Array1, ArrayView2};
use std::str::FromStr;

/// Maximum runtime density-space dimension supported by the shared const-K
/// dispatcher.
pub const MAX_DIMENSION: usize = 32;

/// Default Gaussian covariance eigenvalue threshold, matching the Python
/// reference (`1e-10`). Single source of truth lives in the const-K engine;
/// re-exported here to keep the public `kernel::runtime` path stable.
pub use super::DEFAULT_GAUSSIAN_EIGEN_THRESHOLD;

/// Kernel family used by the runtime API.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelKind {
    /// Uniform (box) kernel with exact inclusive radius `bandwidth / 2`.
    Box,
    /// Gaussian kernel with full covariance/rank/PCA parity semantics.
    Gaussian,
}

impl KernelKind {
    /// Return the canonical lower-case kernel name accepted by the existing
    /// const-generic API.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Gaussian => "gaussian",
        }
    }

    /// Parse a kernel name case-insensitively (`"box"` or `"gaussian"`).
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::UnsupportedKernel`] for any other name.
    pub fn parse(name: &str) -> Result<Self, KernelError> {
        match name.to_lowercase().as_str() {
            "box" => Ok(Self::Box),
            "gaussian" => Ok(Self::Gaussian),
            _ => Err(KernelError::UnsupportedKernel {
                kernel_type: name.to_string(),
            }),
        }
    }
}

impl FromStr for KernelKind {
    type Err = KernelError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Validated runtime kernel configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelConfig {
    /// Kernel family.
    pub kernel: KernelKind,
    /// Finite positive bandwidth.
    pub bandwidth: f64,
    /// Gaussian covariance eigenvalue rank threshold (default `1e-10`).
    /// Ignored for the box kernel but still validated for finiteness.
    pub eigen_threshold: f64,
    /// Force CPU evaluation even when the `gpu` feature/accelerator is
    /// available.
    pub force_cpu: bool,
}

impl KernelConfig {
    /// Create a validated configuration with the default Gaussian threshold
    /// (`1e-10`) and GPU eligibility (`force_cpu = false`).
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::InvalidBandwidth`] unless `bandwidth` is finite
    /// and strictly positive.
    pub fn new(kernel: KernelKind, bandwidth: f64) -> Result<Self, KernelError> {
        let config = Self {
            kernel,
            bandwidth,
            eigen_threshold: DEFAULT_GAUSSIAN_EIGEN_THRESHOLD,
            force_cpu: false,
        };
        config.validate()?;
        Ok(config)
    }

    /// Create a validated box-kernel configuration.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn box_kernel(bandwidth: f64) -> Result<Self, KernelError> {
        Self::new(KernelKind::Box, bandwidth)
    }

    /// Create a validated Gaussian-kernel configuration.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn gaussian(bandwidth: f64) -> Result<Self, KernelError> {
        Self::new(KernelKind::Gaussian, bandwidth)
    }

    /// Set the Gaussian eigenvalue threshold and re-validate.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::InvalidEigenThreshold`] unless `threshold` is
    /// finite and non-negative.
    pub fn with_eigen_threshold(mut self, threshold: f64) -> Result<Self, KernelError> {
        self.eigen_threshold = threshold;
        self.validate()?;
        Ok(self)
    }

    /// Set whether to force CPU evaluation.
    pub fn with_force_cpu(mut self, force_cpu: bool) -> Self {
        self.force_cpu = force_cpu;
        self
    }

    /// Validate bandwidth and Gaussian eigenvalue threshold.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::InvalidBandwidth`] or
    /// [`KernelError::InvalidEigenThreshold`].
    pub fn validate(&self) -> Result<(), KernelError> {
        if !(self.bandwidth.is_finite() && self.bandwidth > 0.0) {
            return Err(KernelError::InvalidBandwidth {
                bandwidth: self.bandwidth,
            });
        }
        if !(self.eigen_threshold.is_finite() && self.eigen_threshold >= 0.0) {
            return Err(KernelError::InvalidEigenThreshold {
                threshold: self.eigen_threshold,
            });
        }
        Ok(())
    }
}

/// CPU worker policy for runtime measure calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerPolicy {
    /// Omitted worker request: use the core/global Rayon pool when `parallel`
    /// is enabled, otherwise the serial CPU path.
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
    /// Returns [`KernelError::InvalidWorkers`] for `Some(0)`.
    pub fn from_requested(workers: Option<usize>) -> Result<Self, KernelError> {
        match workers {
            None => Ok(Self::Default),
            Some(0) => Err(KernelError::InvalidWorkers { workers: 0 }),
            Some(1) => Ok(Self::Serial),
            Some(n) => Ok(Self::Threads(n)),
        }
    }

    /// Validate the policy (`Threads(0)` is rejected).
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::InvalidWorkers`] for zero worker counts.
    pub fn validate(self) -> Result<(), KernelError> {
        if let Self::Threads(0) = self {
            return Err(KernelError::InvalidWorkers { workers: 0 });
        }
        Ok(())
    }
}

/// Requested output shape for runtime measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputRequest {
    /// Compute only the global natural-log value; do not allocate a local
    /// result array.
    GlobalOnly,
    /// Compute and return both local natural-log values and their global mean.
    LocalAndGlobal,
}

/// Natural-log measure result.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasureResult {
    /// Global natural-log value (`mean` of natural locals in row order).
    pub global: f64,
    /// Optional natural-log local values, in row order. Cross-entropy never
    /// returns locals; global-only requests return `None`.
    pub local: Option<Array1<f64>>,
}

/// Runtime TE/CTE embedding specification matching Python `te_observations` /
/// `cte_observations`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddingSpec {
    /// Source history length (positive).
    pub src_hist: usize,
    /// Destination history length (positive).
    pub dest_hist: usize,
    /// Condition history length (positive for CTE; ignored by TE).
    pub cond_hist: usize,
    /// Step size between embedded observations (positive).
    pub step: usize,
}

impl EmbeddingSpec {
    /// Build a validated TE embedding spec (`cond_hist = 0`, ignored by TE).
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::InvalidHistory`] if a history/step is zero.
    pub fn te(src_hist: usize, dest_hist: usize, step: usize) -> Result<Self, KernelError> {
        let spec = Self {
            src_hist,
            dest_hist,
            cond_hist: 0,
            step,
        };
        spec.validate_te()?;
        Ok(spec)
    }

    /// Build a validated CTE embedding spec (all histories and step positive).
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::InvalidHistory`] if a history/step is zero.
    pub fn cte(
        src_hist: usize,
        dest_hist: usize,
        cond_hist: usize,
        step: usize,
    ) -> Result<Self, KernelError> {
        let spec = Self {
            src_hist,
            dest_hist,
            cond_hist,
            step,
        };
        spec.validate_cte()?;
        Ok(spec)
    }

    fn validate_te(self) -> Result<(), KernelError> {
        if self.src_hist == 0 || self.dest_hist == 0 || self.step == 0 {
            return Err(KernelError::InvalidHistory {
                src_hist: self.src_hist,
                dest_hist: self.dest_hist,
                cond_hist: self.cond_hist,
                step: self.step,
            });
        }
        Ok(())
    }

    fn validate_cte(self) -> Result<(), KernelError> {
        if self.src_hist == 0 || self.dest_hist == 0 || self.cond_hist == 0 || self.step == 0 {
            return Err(KernelError::InvalidHistory {
                src_hist: self.src_hist,
                dest_hist: self.dest_hist,
                cond_hist: self.cond_hist,
                step: self.step,
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Borrowed column plans
// ---------------------------------------------------------------------------

/// A single output column backed by a borrowed input view.
///
/// The coordinate for output row `r` is:
/// `start + r * stride - back`.
#[derive(Clone, Copy)]
struct PlannedColumn<'a> {
    view: ArrayView2<'a, f64>,
    col: usize,
    start: usize,
    stride: usize,
    back: usize,
}

/// Runtime column plan referencing borrowed inputs. Building const-K points
/// from this plan avoids any intermediate concatenated or embedded `Array2`.
struct ColumnPlan<'a> {
    columns: Vec<PlannedColumn<'a>>,
    rows: usize,
}

impl<'a> ColumnPlan<'a> {
    fn empty(rows: usize) -> Self {
        Self {
            columns: Vec::new(),
            rows,
        }
    }

    fn from_views(views: &[ArrayView2<'a, f64>], rows: usize) -> Self {
        let mut plan = Self::empty(rows);
        for view in views.iter().copied() {
            plan.push_contiguous(view);
        }
        plan
    }

    fn push_contiguous(&mut self, view: ArrayView2<'a, f64>) {
        for col in 0..view.ncols() {
            self.columns.push(PlannedColumn {
                view,
                col,
                start: 0,
                stride: 1,
                back: 0,
            });
        }
    }

    /// Push an oldest-first history block, multivariate columns lag-major.
    fn push_history(
        &mut self,
        view: ArrayView2<'a, f64>,
        hist_len: usize,
        step: usize,
        max_delay: usize,
    ) {
        for lag in 0..hist_len {
            // lag 0 is oldest (largest offset back from the base index).
            let back = (hist_len - lag) * step;
            for col in 0..view.ncols() {
                self.columns.push(PlannedColumn {
                    view,
                    col,
                    start: max_delay,
                    stride: step,
                    back,
                });
            }
        }
    }

    /// Push a destination-future block at the current base index.
    fn push_future(&mut self, view: ArrayView2<'a, f64>, step: usize, max_delay: usize) {
        for col in 0..view.ncols() {
            self.columns.push(PlannedColumn {
                view,
                col,
                start: max_delay,
                stride: step,
                back: 0,
            });
        }
    }

    fn ncols(&self) -> usize {
        self.columns.len()
    }

    fn build_points<const K: usize>(&self) -> Result<Vec<[f64; K]>, KernelError> {
        if self.columns.len() != K {
            return Err(KernelError::DimensionMismatch {
                expected: K,
                actual: self.columns.len(),
            });
        }
        if self.rows == 0 {
            return Err(KernelError::EmptyData);
        }
        let mut points = Vec::with_capacity(self.rows);
        for out_row in 0..self.rows {
            let mut point = [0.0f64; K];
            for (idx, column) in self.columns.iter().enumerate() {
                let base = out_row
                    .checked_mul(column.stride)
                    .and_then(|v| column.start.checked_add(v))
                    .ok_or(KernelError::DimensionOverflow)?;
                let row = base
                    .checked_sub(column.back)
                    .ok_or(KernelError::IndexOutOfBounds {
                        row: base,
                        column: column.col,
                    })?;
                if row >= column.view.nrows() || column.col >= column.view.ncols() {
                    return Err(KernelError::IndexOutOfBounds {
                        row,
                        column: column.col,
                    });
                }
                point[idx] = column.view[[row, column.col]];
            }
            points.push(point);
        }
        Ok(points)
    }
}

// ---------------------------------------------------------------------------
// Shared runtime dimension dispatcher and const-K engine wrapper
// ---------------------------------------------------------------------------

/// Type-erased density space. Measure formulas only see this trait, so they
/// are compiled once rather than once per const-K dispatch arm.
trait RuntimeSpace {
    fn evaluate_self(&self, workers: WorkerPolicy) -> Result<Array1<f64>, KernelError>;
    fn cross_entropy_at(
        &self,
        plan: &ColumnPlan<'_>,
        workers: WorkerPolicy,
    ) -> Result<f64, KernelError>;
}

struct ConstSpace<const K: usize> {
    estimator: KernelEntropy<K>,
}

impl<const K: usize> RuntimeSpace for ConstSpace<K> {
    fn evaluate_self(&self, workers: WorkerPolicy) -> Result<Array1<f64>, KernelError> {
        run_worker_policy(workers, || self.estimator.try_kde_probability_density())
    }

    fn cross_entropy_at(
        &self,
        plan: &ColumnPlan<'_>,
        workers: WorkerPolicy,
    ) -> Result<f64, KernelError> {
        let points = plan.build_points::<K>()?;
        run_worker_policy(workers, || {
            self.estimator.try_cross_entropy_at_points_slice(&points)
        })
    }
}

fn build_const_space<const K: usize>(
    plan: &ColumnPlan<'_>,
    config: &KernelConfig,
) -> Result<ConstSpace<K>, KernelError> {
    let points = plan.build_points::<K>()?;
    let mut estimator = KernelEntropy::<K>::try_from_points_with_runtime_config(
        points,
        config.kernel.as_str(),
        config.bandwidth,
        config.eigen_threshold,
    )?;
    if config.force_cpu {
        estimator.set_force_cpu(true);
    }
    Ok(ConstSpace { estimator })
}

/// The single shared runtime-dimension dispatch match (`K = 1..=32`). The
/// branch runs once per density space, outside all hot inner loops.
fn build_space(
    plan: &ColumnPlan<'_>,
    config: &KernelConfig,
) -> Result<Box<dyn RuntimeSpace>, KernelError> {
    match plan.ncols() {
        0 => Err(KernelError::EmptyColumns { block: 0 }),
        1 => Ok(Box::new(build_const_space::<1>(plan, config)?)),
        2 => Ok(Box::new(build_const_space::<2>(plan, config)?)),
        3 => Ok(Box::new(build_const_space::<3>(plan, config)?)),
        4 => Ok(Box::new(build_const_space::<4>(plan, config)?)),
        5 => Ok(Box::new(build_const_space::<5>(plan, config)?)),
        6 => Ok(Box::new(build_const_space::<6>(plan, config)?)),
        7 => Ok(Box::new(build_const_space::<7>(plan, config)?)),
        8 => Ok(Box::new(build_const_space::<8>(plan, config)?)),
        9 => Ok(Box::new(build_const_space::<9>(plan, config)?)),
        10 => Ok(Box::new(build_const_space::<10>(plan, config)?)),
        11 => Ok(Box::new(build_const_space::<11>(plan, config)?)),
        12 => Ok(Box::new(build_const_space::<12>(plan, config)?)),
        13 => Ok(Box::new(build_const_space::<13>(plan, config)?)),
        14 => Ok(Box::new(build_const_space::<14>(plan, config)?)),
        15 => Ok(Box::new(build_const_space::<15>(plan, config)?)),
        16 => Ok(Box::new(build_const_space::<16>(plan, config)?)),
        17 => Ok(Box::new(build_const_space::<17>(plan, config)?)),
        18 => Ok(Box::new(build_const_space::<18>(plan, config)?)),
        19 => Ok(Box::new(build_const_space::<19>(plan, config)?)),
        20 => Ok(Box::new(build_const_space::<20>(plan, config)?)),
        21 => Ok(Box::new(build_const_space::<21>(plan, config)?)),
        22 => Ok(Box::new(build_const_space::<22>(plan, config)?)),
        23 => Ok(Box::new(build_const_space::<23>(plan, config)?)),
        24 => Ok(Box::new(build_const_space::<24>(plan, config)?)),
        25 => Ok(Box::new(build_const_space::<25>(plan, config)?)),
        26 => Ok(Box::new(build_const_space::<26>(plan, config)?)),
        27 => Ok(Box::new(build_const_space::<27>(plan, config)?)),
        28 => Ok(Box::new(build_const_space::<28>(plan, config)?)),
        29 => Ok(Box::new(build_const_space::<29>(plan, config)?)),
        30 => Ok(Box::new(build_const_space::<30>(plan, config)?)),
        31 => Ok(Box::new(build_const_space::<31>(plan, config)?)),
        32 => Ok(Box::new(build_const_space::<32>(plan, config)?)),
        dimension => Err(KernelError::UnsupportedDimension { dimension }),
    }
}

// ---------------------------------------------------------------------------
// Worker policy execution and scoped pool cache
// ---------------------------------------------------------------------------

#[cfg(feature = "parallel")]
fn run_worker_policy<T, F>(workers: WorkerPolicy, f: F) -> Result<T, KernelError>
where
    F: FnOnce() -> Result<T, KernelError> + Send,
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
fn run_worker_policy<T, F>(workers: WorkerPolicy, f: F) -> Result<T, KernelError>
where
    F: FnOnce() -> Result<T, KernelError>,
{
    workers.validate()?;
    // Feature-off builds have no Rayon pools: Default, Serial and Threads(n)
    // all execute serially on the calling thread (or via the GPU tier when
    // eligible). This is the documented defined behavior for `parallel`-off.
    let _ = workers;
    f()
}

#[cfg(feature = "parallel")]
fn scoped_pool(threads: usize) -> Result<std::sync::Arc<rayon::ThreadPool>, KernelError> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let pools = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = pools.lock().map_err(|_| KernelError::WorkerPoolFailed {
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
        .map_err(|error| KernelError::WorkerPoolFailed {
            workers: threads,
            detail: error.to_string(),
        })?;
    let pool = Arc::new(pool);
    let mut guard = pools.lock().map_err(|_| KernelError::WorkerPoolFailed {
        workers: threads,
        detail: "worker pool cache is poisoned".to_string(),
    })?;
    Ok(Arc::clone(guard.entry(threads).or_insert(pool)))
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

struct ValidatedBlocks {
    rows: usize,
    cols: usize,
}

fn validate_finite_view(
    view: &ArrayView2<'_, f64>,
    column_offset: usize,
) -> Result<(), KernelError> {
    for row in 0..view.nrows() {
        for col in 0..view.ncols() {
            let value = view[[row, col]];
            if !value.is_finite() {
                return Err(KernelError::NonFiniteInput {
                    row,
                    column: column_offset + col,
                });
            }
        }
    }
    Ok(())
}

fn validate_single_frame(view: &ArrayView2<'_, f64>) -> Result<(), KernelError> {
    if view.nrows() == 0 {
        return Err(KernelError::EmptyData);
    }
    if view.ncols() == 0 {
        return Err(KernelError::EmptyColumns { block: 0 });
    }
    validate_finite_view(view, 0)
}

fn validate_blocks(
    blocks: &[ArrayView2<'_, f64>],
    minimum: usize,
) -> Result<ValidatedBlocks, KernelError> {
    let actual = blocks.len();
    if actual < minimum {
        return Err(KernelError::TooFewVariables { minimum, actual });
    }
    let rows = blocks[0].nrows();
    if rows == 0 {
        return Err(KernelError::EmptyData);
    }
    let mut cols = 0usize;
    let mut column_offset = 0usize;
    for (block, view) in blocks.iter().enumerate() {
        if view.nrows() == 0 {
            return Err(KernelError::RowCountMismatch {
                expected: rows,
                actual: 0,
            });
        }
        if view.nrows() != rows {
            return Err(KernelError::RowCountMismatch {
                expected: rows,
                actual: view.nrows(),
            });
        }
        if view.ncols() == 0 {
            return Err(KernelError::EmptyColumns { block });
        }
        validate_finite_view(view, column_offset)?;
        column_offset = column_offset
            .checked_add(view.ncols())
            .ok_or(KernelError::DimensionOverflow)?;
        cols = cols
            .checked_add(view.ncols())
            .ok_or(KernelError::DimensionOverflow)?;
    }
    if cols > MAX_DIMENSION {
        return Err(KernelError::UnsupportedDimension { dimension: cols });
    }
    Ok(ValidatedBlocks { rows, cols })
}

fn ensure_len(density: &Array1<f64>, rows: usize) -> Result<(), KernelError> {
    if density.len() != rows {
        return Err(KernelError::RowCountMismatch {
            expected: rows,
            actual: density.len(),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Formula helpers
// ---------------------------------------------------------------------------

fn entropy_local(density: f64) -> f64 {
    if density > 0.0 { -density.ln() } else { 0.0 }
}

/// Python TE/CTE local rule: compute the ratio log, then map any `inf`/`nan`
/// (including zero/zero and division by zero) to `0`.
fn te_cte_local(numerator: f64, denominator: f64) -> f64 {
    let value = (numerator / denominator).ln();
    if value.is_finite() { value } else { 0.0 }
}

/// MI/CMI local rule: `ln(numerator / denominator)` with no sanitisation.
fn finish_ratio_log(
    mut numerator: Array1<f64>,
    denominator: &Array1<f64>,
    output: OutputRequest,
) -> Result<MeasureResult, KernelError> {
    let rows = numerator.len();
    if rows == 0 {
        return Err(KernelError::EmptyData);
    }
    if denominator.len() != rows {
        return Err(KernelError::RowCountMismatch {
            expected: rows,
            actual: denominator.len(),
        });
    }
    match output {
        OutputRequest::GlobalOnly => {
            let mut sum = 0.0;
            for row in 0..rows {
                sum += (numerator[row] / denominator[row]).ln();
            }
            Ok(MeasureResult {
                global: sum / rows as f64,
                local: None,
            })
        }
        OutputRequest::LocalAndGlobal => {
            let mut sum = 0.0;
            for row in 0..rows {
                let local = (numerator[row] / denominator[row]).ln();
                numerator[row] = local;
                sum += local;
            }
            Ok(MeasureResult {
                global: sum / rows as f64,
                local: Some(numerator),
            })
        }
    }
}

/// TE/CTE local rule: ratio log with non-finite values mapped to zero.
fn finish_sanitized_log(
    mut numerator: Array1<f64>,
    denominator: &Array1<f64>,
    output: OutputRequest,
) -> Result<MeasureResult, KernelError> {
    let rows = numerator.len();
    if rows == 0 {
        return Err(KernelError::EmptyData);
    }
    if denominator.len() != rows {
        return Err(KernelError::RowCountMismatch {
            expected: rows,
            actual: denominator.len(),
        });
    }
    match output {
        OutputRequest::GlobalOnly => {
            let mut sum = 0.0;
            for row in 0..rows {
                sum += te_cte_local(numerator[row], denominator[row]);
            }
            Ok(MeasureResult {
                global: sum / rows as f64,
                local: None,
            })
        }
        OutputRequest::LocalAndGlobal => {
            let mut sum = 0.0;
            for row in 0..rows {
                let local = te_cte_local(numerator[row], denominator[row]);
                numerator[row] = local;
                sum += local;
            }
            Ok(MeasureResult {
                global: sum / rows as f64,
                local: Some(numerator),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Public measure entry points
// ---------------------------------------------------------------------------

/// Entropy / joint entropy over one or more variable blocks.
///
/// Columns are concatenated in variable/block order into one density space
/// (pass a single view for simple entropy; multiple views for joint entropy).
/// Local values are `-ln(density)` for positive density and `0` otherwise;
/// global is the mean of natural locals.
///
/// # Errors
///
/// Returns structured [`KernelError`] for invalid config/workers, missing or
/// empty blocks, mismatched rows, non-finite values, dimensions above
/// [`MAX_DIMENSION`], or Gaussian degeneracy (e.g. N=1/rank zero).
pub fn entropy<'a>(
    variables: &[ArrayView2<'a, f64>],
    config: &KernelConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, KernelError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_blocks(variables, 1)?;
    let rows = validated.rows;
    let plan = ColumnPlan::from_views(variables, rows);
    let space = build_space(&plan, config)?;
    let mut densities = space.evaluate_self(workers)?;
    ensure_len(&densities, rows)?;
    match output {
        OutputRequest::GlobalOnly => {
            let mut sum = 0.0;
            for &density in densities.iter() {
                sum += entropy_local(density);
            }
            Ok(MeasureResult {
                global: sum / rows as f64,
                local: None,
            })
        }
        OutputRequest::LocalAndGlobal => {
            let mut sum = 0.0;
            for row in 0..rows {
                let local = entropy_local(densities[row]);
                densities[row] = local;
                sum += local;
            }
            Ok(MeasureResult {
                global: sum / rows as f64,
                local: Some(densities),
            })
        }
    }
}

/// Cross-entropy `H(P || Q)` in nats, global only.
///
/// Only `q_variables` is modelled; `p_variables` supplies query points and may
/// have a different row count, but P and Q must have equal total column counts.
/// P rows with zero Q density contribute `0` to the log sum while remaining in
/// the `1 / n_P` denominator; no P covariance/tree/model is built. Cross-entropy
/// has no locals, so [`MeasureResult::local`] is always `None`.
///
/// # Errors
///
/// Returns structured [`KernelError`] for invalid config/workers, missing or
/// empty blocks, non-finite values, column mismatches, dimensions above
/// [`MAX_DIMENSION`], or invalid Q models (e.g. Gaussian N=1/rank zero).
pub fn cross_entropy<'a>(
    p_variables: &[ArrayView2<'a, f64>],
    q_variables: &[ArrayView2<'a, f64>],
    config: &KernelConfig,
    workers: WorkerPolicy,
) -> Result<MeasureResult, KernelError> {
    config.validate()?;
    workers.validate()?;
    let p_valid = validate_blocks(p_variables, 1)?;
    let q_valid = validate_blocks(q_variables, 1)?;
    if p_valid.cols != q_valid.cols {
        return Err(KernelError::DimensionMismatch {
            expected: q_valid.cols,
            actual: p_valid.cols,
        });
    }
    let q_plan = ColumnPlan::from_views(q_variables, q_valid.rows);
    let q_space = build_space(&q_plan, config)?;
    let p_plan = ColumnPlan::from_views(p_variables, p_valid.rows);
    let global = q_space.cross_entropy_at(&p_plan, workers)?;
    Ok(MeasureResult {
        global,
        local: None,
    })
}

/// Mutual information for arbitrary `>= 2` variable blocks (multivariate
/// variables allowed).
///
/// Computes `ln(p_joint / prod_i p_i)` per row with no zero/inf sanitisation,
/// matching the Python reference formula. Global is the mean of natural locals.
///
/// # Errors
///
/// Returns structured [`KernelError`] for invalid config/workers, fewer than
/// two variables, empty/mismatched blocks, non-finite values, total dimension
/// above [`MAX_DIMENSION`], or Gaussian degeneracy.
pub fn mutual_information<'a>(
    variables: &[ArrayView2<'a, f64>],
    config: &KernelConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, KernelError> {
    config.validate()?;
    workers.validate()?;
    let validated = validate_blocks(variables, 2)?;
    let rows = validated.rows;
    let joint_plan = ColumnPlan::from_views(variables, rows);
    let joint_space = build_space(&joint_plan, config)?;
    let joint_density = joint_space.evaluate_self(workers)?;
    drop(joint_space);
    ensure_len(&joint_density, rows)?;

    let mut product = Array1::<f64>::from_elem(rows, 1.0);
    for variable in variables.iter().copied() {
        let mut plan = ColumnPlan::empty(rows);
        plan.push_contiguous(variable);
        let space = build_space(&plan, config)?;
        let density = space.evaluate_self(workers)?;
        drop(space);
        ensure_len(&density, rows)?;
        for row in 0..rows {
            product[row] *= density[row];
        }
    }
    finish_ratio_log(joint_density, &product, output)
}

/// Conditional mutual information for arbitrary `>= 2` data blocks and
/// `>= 1` conditioning blocks (all blocks may be multivariate).
///
/// Generalised Python/WP2 formula:
/// `ln((p_all_z * p_z) / prod_i p_i_z)` per row with no zero/inf
/// sanitisation, where `all_z` concatenates all data blocks followed by all
/// condition blocks, and each `p_i_z` models data block `i` followed by all
/// condition blocks. Global is the mean of natural locals.
///
/// # Errors
///
/// Returns structured [`KernelError`] for invalid config/workers, fewer than
/// two data blocks or no condition blocks, empty/mismatched blocks, non-finite
/// values, combined dimension above [`MAX_DIMENSION`], or Gaussian degeneracy.
pub fn conditional_mutual_information<'a>(
    data: &[ArrayView2<'a, f64>],
    cond: &[ArrayView2<'a, f64>],
    config: &KernelConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, KernelError> {
    config.validate()?;
    workers.validate()?;
    let data_valid = validate_blocks(data, 2)?;
    let cond_valid = validate_blocks(cond, 1)?;
    if cond_valid.rows != data_valid.rows {
        return Err(KernelError::RowCountMismatch {
            expected: data_valid.rows,
            actual: cond_valid.rows,
        });
    }
    let total_cols = data_valid
        .cols
        .checked_add(cond_valid.cols)
        .ok_or(KernelError::DimensionOverflow)?;
    if total_cols > MAX_DIMENSION {
        return Err(KernelError::UnsupportedDimension {
            dimension: total_cols,
        });
    }
    let rows = data_valid.rows;

    // p(all data variables, all condition blocks)
    let mut joint_plan = ColumnPlan::empty(rows);
    for view in data.iter().copied() {
        joint_plan.push_contiguous(view);
    }
    for view in cond.iter().copied() {
        joint_plan.push_contiguous(view);
    }
    let joint_space = build_space(&joint_plan, config)?;
    let mut numerator = joint_space.evaluate_self(workers)?;
    drop(joint_space);
    ensure_len(&numerator, rows)?;

    // p(all condition blocks)
    let cond_plan = ColumnPlan::from_views(cond, rows);
    let cond_space = build_space(&cond_plan, config)?;
    let p_cond = cond_space.evaluate_self(workers)?;
    drop(cond_space);
    ensure_len(&p_cond, rows)?;
    for row in 0..rows {
        numerator[row] *= p_cond[row];
    }

    // prod_i p(data_i, all condition blocks)
    let mut denominator = Array1::<f64>::from_elem(rows, 1.0);
    for data_var in data.iter().copied() {
        let mut plan = ColumnPlan::empty(rows);
        plan.push_contiguous(data_var);
        for cond_var in cond.iter().copied() {
            plan.push_contiguous(cond_var);
        }
        let space = build_space(&plan, config)?;
        let density = space.evaluate_self(workers)?;
        drop(space);
        ensure_len(&density, rows)?;
        for row in 0..rows {
            denominator[row] *= density[row];
        }
    }
    finish_ratio_log(numerator, &denominator, output)
}

// ---------------------------------------------------------------------------
// Dynamic TE / CTE embedding and spaces
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum TeSpace {
    Joint,
    DestPast,
    SrcDestPast,
    DestPastFuture,
}

#[derive(Clone, Copy)]
enum CteSpace {
    Joint,
    DestPastCond,
    SrcDestPastCond,
    DestPastFutureCond,
}

fn te_plan<'a>(
    source: ArrayView2<'a, f64>,
    dest: ArrayView2<'a, f64>,
    kind: TeSpace,
    embedding: EmbeddingSpec,
    max_delay: usize,
    rows: usize,
) -> ColumnPlan<'a> {
    let mut plan = ColumnPlan::empty(rows);
    match kind {
        TeSpace::Joint => {
            plan.push_history(source, embedding.src_hist, embedding.step, max_delay);
            plan.push_history(dest, embedding.dest_hist, embedding.step, max_delay);
            plan.push_future(dest, embedding.step, max_delay);
        }
        TeSpace::DestPast => {
            plan.push_history(dest, embedding.dest_hist, embedding.step, max_delay);
        }
        TeSpace::SrcDestPast => {
            plan.push_history(source, embedding.src_hist, embedding.step, max_delay);
            plan.push_history(dest, embedding.dest_hist, embedding.step, max_delay);
        }
        TeSpace::DestPastFuture => {
            plan.push_history(dest, embedding.dest_hist, embedding.step, max_delay);
            plan.push_future(dest, embedding.step, max_delay);
        }
    }
    plan
}

#[allow(clippy::too_many_arguments)]
fn evaluate_te_space(
    source: ArrayView2<'_, f64>,
    dest: ArrayView2<'_, f64>,
    kind: TeSpace,
    embedding: EmbeddingSpec,
    max_delay: usize,
    rows: usize,
    config: &KernelConfig,
    workers: WorkerPolicy,
) -> Result<Array1<f64>, KernelError> {
    let plan = te_plan(source, dest, kind, embedding, max_delay, rows);
    let space = build_space(&plan, config)?;
    let density = space.evaluate_self(workers)?;
    ensure_len(&density, rows)?;
    Ok(density)
}

fn cte_plan<'a>(
    source: ArrayView2<'a, f64>,
    dest: ArrayView2<'a, f64>,
    cond: ArrayView2<'a, f64>,
    kind: CteSpace,
    embedding: EmbeddingSpec,
    max_delay: usize,
    rows: usize,
) -> ColumnPlan<'a> {
    let mut plan = ColumnPlan::empty(rows);
    match kind {
        CteSpace::Joint => {
            plan.push_history(source, embedding.src_hist, embedding.step, max_delay);
            plan.push_history(dest, embedding.dest_hist, embedding.step, max_delay);
            plan.push_future(dest, embedding.step, max_delay);
            plan.push_history(cond, embedding.cond_hist, embedding.step, max_delay);
        }
        CteSpace::DestPastCond => {
            plan.push_history(dest, embedding.dest_hist, embedding.step, max_delay);
            plan.push_history(cond, embedding.cond_hist, embedding.step, max_delay);
        }
        CteSpace::SrcDestPastCond => {
            plan.push_history(source, embedding.src_hist, embedding.step, max_delay);
            plan.push_history(dest, embedding.dest_hist, embedding.step, max_delay);
            plan.push_history(cond, embedding.cond_hist, embedding.step, max_delay);
        }
        CteSpace::DestPastFutureCond => {
            plan.push_history(dest, embedding.dest_hist, embedding.step, max_delay);
            plan.push_future(dest, embedding.step, max_delay);
            plan.push_history(cond, embedding.cond_hist, embedding.step, max_delay);
        }
    }
    plan
}

#[allow(clippy::too_many_arguments)]
fn evaluate_cte_space(
    source: ArrayView2<'_, f64>,
    dest: ArrayView2<'_, f64>,
    cond: ArrayView2<'_, f64>,
    kind: CteSpace,
    embedding: EmbeddingSpec,
    max_delay: usize,
    rows: usize,
    config: &KernelConfig,
    workers: WorkerPolicy,
) -> Result<Array1<f64>, KernelError> {
    let plan = cte_plan(source, dest, cond, kind, embedding, max_delay, rows);
    let space = build_space(&plan, config)?;
    let density = space.evaluate_self(workers)?;
    ensure_len(&density, rows)?;
    Ok(density)
}

fn validate_te_frames(
    source: ArrayView2<'_, f64>,
    dest: ArrayView2<'_, f64>,
) -> Result<usize, KernelError> {
    validate_single_frame(&source)?;
    validate_single_frame(&dest)?;
    if source.nrows() != dest.nrows() {
        return Err(KernelError::RowCountMismatch {
            expected: source.nrows(),
            actual: dest.nrows(),
        });
    }
    Ok(source.nrows())
}

fn validate_cte_frames(
    source: ArrayView2<'_, f64>,
    dest: ArrayView2<'_, f64>,
    cond: ArrayView2<'_, f64>,
) -> Result<usize, KernelError> {
    let rows = validate_te_frames(source, dest)?;
    validate_single_frame(&cond)?;
    if cond.nrows() != rows {
        return Err(KernelError::RowCountMismatch {
            expected: rows,
            actual: cond.nrows(),
        });
    }
    Ok(rows)
}

/// Transfer entropy `T(X -> Y)` with runtime histories/step and dynamic
/// embedding from borrowed source/destination views.
///
/// Spaces follow Python order `[xp, yp, yf]` (joint), `[yp, yf]`,
/// `[xp, yp]`, `[yp]`; local values follow Python's ratio formula with
/// non-finite results mapped to zero. `embedding.cond_hist` is ignored.
/// `prop_time`/offset slicing is binding/Python-side.
///
/// # Errors
///
/// Returns structured [`KernelError`] for invalid config/workers/history,
/// empty/mismatched/non-finite inputs, `max_delay >= n`, dimensions above
/// [`MAX_DIMENSION`], or Gaussian degeneracy.
#[allow(clippy::too_many_arguments)]
pub fn transfer_entropy<'a>(
    source: ArrayView2<'a, f64>,
    dest: ArrayView2<'a, f64>,
    embedding: EmbeddingSpec,
    config: &KernelConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, KernelError> {
    config.validate()?;
    workers.validate()?;
    embedding.validate_te()?;
    let n = validate_te_frames(source, dest)?;
    let max_hist = embedding.src_hist.max(embedding.dest_hist);
    let max_delay = max_hist
        .checked_mul(embedding.step)
        .ok_or(KernelError::HistoryOverflow)?;
    if max_delay >= n {
        return Err(KernelError::HistoryTooLong {
            n_samples: n,
            max_delay,
        });
    }
    let rows = (n - max_delay).div_ceil(embedding.step);
    let src_cols = source.ncols();
    let dest_cols = dest.ncols();
    let xp_cols = embedding
        .src_hist
        .checked_mul(src_cols)
        .ok_or(KernelError::DimensionOverflow)?;
    let yp_cols = embedding
        .dest_hist
        .checked_mul(dest_cols)
        .ok_or(KernelError::DimensionOverflow)?;
    let joint_cols = xp_cols
        .checked_add(yp_cols)
        .and_then(|value| value.checked_add(dest_cols))
        .ok_or(KernelError::DimensionOverflow)?;
    let xp_yp_cols = xp_cols
        .checked_add(yp_cols)
        .ok_or(KernelError::DimensionOverflow)?;
    let yp_yf_cols = yp_cols
        .checked_add(dest_cols)
        .ok_or(KernelError::DimensionOverflow)?;
    for dimension in [joint_cols, yp_yf_cols, xp_yp_cols, yp_cols] {
        if dimension > MAX_DIMENSION {
            return Err(KernelError::UnsupportedDimension { dimension });
        }
    }

    let mut numerator = evaluate_te_space(
        source,
        dest,
        TeSpace::Joint,
        embedding,
        max_delay,
        rows,
        config,
        workers,
    )?;
    let p_dest_past = evaluate_te_space(
        source,
        dest,
        TeSpace::DestPast,
        embedding,
        max_delay,
        rows,
        config,
        workers,
    )?;
    for row in 0..rows {
        numerator[row] *= p_dest_past[row];
    }
    drop(p_dest_past);

    let mut denominator = evaluate_te_space(
        source,
        dest,
        TeSpace::SrcDestPast,
        embedding,
        max_delay,
        rows,
        config,
        workers,
    )?;
    let p_dest_past_future = evaluate_te_space(
        source,
        dest,
        TeSpace::DestPastFuture,
        embedding,
        max_delay,
        rows,
        config,
        workers,
    )?;
    for row in 0..rows {
        denominator[row] *= p_dest_past_future[row];
    }
    drop(p_dest_past_future);
    finish_sanitized_log(numerator, &denominator, output)
}

/// Conditional transfer entropy `T(X -> Y | Z)` with runtime histories/step
/// and dynamic embedding from borrowed source/destination/condition views.
///
/// Spaces follow Python order `[xp, yp, yf, zp]` (joint), `[yp, zp]`,
/// `[xp, yp, zp]`, `[yp, yf, zp]`; local values follow Python's ratio formula
/// with non-finite results mapped to zero. `prop_time`/offset slicing is
/// binding/Python-side.
///
/// # Errors
///
/// Returns structured [`KernelError`] for invalid config/workers/history,
/// empty/mismatched/non-finite inputs, `max_delay >= n`, dimensions above
/// [`MAX_DIMENSION`], or Gaussian degeneracy.
#[allow(clippy::too_many_arguments)]
pub fn conditional_transfer_entropy<'a>(
    source: ArrayView2<'a, f64>,
    dest: ArrayView2<'a, f64>,
    cond: ArrayView2<'a, f64>,
    embedding: EmbeddingSpec,
    config: &KernelConfig,
    output: OutputRequest,
    workers: WorkerPolicy,
) -> Result<MeasureResult, KernelError> {
    config.validate()?;
    workers.validate()?;
    embedding.validate_cte()?;
    let n = validate_cte_frames(source, dest, cond)?;
    let max_hist = embedding
        .src_hist
        .max(embedding.dest_hist)
        .max(embedding.cond_hist);
    let max_delay = max_hist
        .checked_mul(embedding.step)
        .ok_or(KernelError::HistoryOverflow)?;
    if max_delay >= n {
        return Err(KernelError::HistoryTooLong {
            n_samples: n,
            max_delay,
        });
    }
    let rows = (n - max_delay).div_ceil(embedding.step);
    let src_cols = source.ncols();
    let dest_cols = dest.ncols();
    let cond_cols = cond.ncols();
    let xp_cols = embedding
        .src_hist
        .checked_mul(src_cols)
        .ok_or(KernelError::DimensionOverflow)?;
    let yp_cols = embedding
        .dest_hist
        .checked_mul(dest_cols)
        .ok_or(KernelError::DimensionOverflow)?;
    let zp_cols = embedding
        .cond_hist
        .checked_mul(cond_cols)
        .ok_or(KernelError::DimensionOverflow)?;
    let joint_cols = xp_cols
        .checked_add(yp_cols)
        .and_then(|value| value.checked_add(dest_cols))
        .and_then(|value| value.checked_add(zp_cols))
        .ok_or(KernelError::DimensionOverflow)?;
    let yp_zp_cols = yp_cols
        .checked_add(zp_cols)
        .ok_or(KernelError::DimensionOverflow)?;
    let xp_yp_zp_cols = xp_cols
        .checked_add(yp_cols)
        .and_then(|value| value.checked_add(zp_cols))
        .ok_or(KernelError::DimensionOverflow)?;
    let yp_yf_zp_cols = yp_cols
        .checked_add(dest_cols)
        .and_then(|value| value.checked_add(zp_cols))
        .ok_or(KernelError::DimensionOverflow)?;
    for dimension in [joint_cols, yp_zp_cols, xp_yp_zp_cols, yp_yf_zp_cols] {
        if dimension > MAX_DIMENSION {
            return Err(KernelError::UnsupportedDimension { dimension });
        }
    }

    let mut numerator = evaluate_cte_space(
        source,
        dest,
        cond,
        CteSpace::Joint,
        embedding,
        max_delay,
        rows,
        config,
        workers,
    )?;
    let p_dest_past_cond = evaluate_cte_space(
        source,
        dest,
        cond,
        CteSpace::DestPastCond,
        embedding,
        max_delay,
        rows,
        config,
        workers,
    )?;
    for row in 0..rows {
        numerator[row] *= p_dest_past_cond[row];
    }
    drop(p_dest_past_cond);

    let mut denominator = evaluate_cte_space(
        source,
        dest,
        cond,
        CteSpace::SrcDestPastCond,
        embedding,
        max_delay,
        rows,
        config,
        workers,
    )?;
    let p_dest_past_future_cond = evaluate_cte_space(
        source,
        dest,
        cond,
        CteSpace::DestPastFutureCond,
        embedding,
        max_delay,
        rows,
        config,
        workers,
    )?;
    for row in 0..rows {
        denominator[row] *= p_dest_past_future_cond[row];
    }
    drop(p_dest_past_future_cond);
    finish_sanitized_log(numerator, &denominator, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_scalar_close(got: f64, want: f64, context: &str) {
        assert!(
            (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "{context}: got {got}, want {want}"
        );
    }

    fn arange2(rows: usize, cols: usize) -> ndarray::Array2<f64> {
        ndarray::Array2::from_shape_fn((rows, cols), |(r, c)| (r * 100 + c) as f64)
    }

    fn range_source(n: usize) -> ndarray::Array2<f64> {
        ndarray::Array2::from_shape_fn((n, 1), |(r, _)| r as f64)
    }

    /// TE embedded plan columns must match Python oldest-first/multivariate
    /// lag-major slicing exactly.
    #[test]
    fn te_plan_matches_python_embedding_columns() {
        let n = 8;
        let src = arange2(n, 2);
        let dest = arange2(n, 2);
        let spec = EmbeddingSpec::te(2, 2, 1).unwrap();
        let max_delay = 2;
        let rows = n - max_delay;
        let plan = te_plan(
            src.view(),
            dest.view(),
            TeSpace::Joint,
            spec,
            max_delay,
            rows,
        );
        assert_eq!(plan.ncols(), 2 * 2 + 2 * 2 + 2);
        // base rows: 2, 3, 4, 5, 6, 7; exact dimension is 10 columns.
        let points = plan.build_points::<10>().unwrap();
        for (out_row, point) in points.iter().enumerate() {
            let base = max_delay + out_row;
            let x_old = (base - 2) as f64;
            let x_new = (base - 1) as f64;
            let y_old = (base - 2) as f64;
            let y_new = (base - 1) as f64;
            let y_future = base as f64;
            let expected = [
                x_old * 100.0,
                x_old * 100.0 + 1.0,
                x_new * 100.0,
                x_new * 100.0 + 1.0,
                y_old * 100.0,
                y_old * 100.0 + 1.0,
                y_new * 100.0,
                y_new * 100.0 + 1.0,
                y_future * 100.0,
                y_future * 100.0 + 1.0,
            ];
            assert_eq!(point, &expected, "row {out_row}");
        }
    }

    #[test]
    fn cte_plan_matches_python_embedding_columns_and_steps() {
        let n = 11;
        let src = range_source(n);
        let dest = ndarray::Array2::from_shape_fn((n, 1), |(r, _)| (r + 100) as f64);
        let cond = ndarray::Array2::from_shape_fn((n, 1), |(r, _)| (r + 1000) as f64);
        let spec = EmbeddingSpec::cte(2, 1, 2, 2).unwrap();
        let max_delay = 4;
        let rows = (n - max_delay).div_ceil(2);
        assert_eq!(rows, 4);
        // base indices 4, 6, 8, 10
        let plan = cte_plan(
            src.view(),
            dest.view(),
            cond.view(),
            CteSpace::Joint,
            spec,
            max_delay,
            rows,
        );
        assert_eq!(plan.ncols(), 2 + 1 + 1 + 2);
        let points = plan.build_points::<6>().unwrap();
        for (out_row, point) in points.iter().enumerate() {
            let base = max_delay + out_row * 2;
            let expected = [
                (base - 4) as f64,
                (base - 2) as f64,
                (base - 2 + 100) as f64,
                (base + 100) as f64,
                (base - 4 + 1000) as f64,
                (base - 2 + 1000) as f64,
            ];
            assert_eq!(point, &expected, "row {out_row}");
        }
    }

    #[test]
    fn formula_zero_inf_semantics_match_python_reference() {
        // Entropy: zero density and NaN local contribution both become 0.
        assert_eq!(entropy_local(0.0), 0.0);
        assert_eq!(entropy_local(f64::NAN), 0.0);
        assert_eq!(entropy_local(-1.0), 0.0);
        assert_scalar_close(entropy_local(2.0_f64.exp()), -2.0, "entropy positive");

        // TE/CTE: ratio log then non-finite -> 0.
        assert_eq!(te_cte_local(0.0, 1.0), 0.0);
        assert_eq!(te_cte_local(1.0, 0.0), 0.0);
        assert_eq!(te_cte_local(0.0, 0.0), 0.0);
        assert_eq!(te_cte_local(f64::NAN, 1.0), 0.0);
        assert_eq!(te_cte_local(f64::INFINITY, 1.0), 0.0);
        assert_scalar_close(te_cte_local(6.0, 2.0), 3.0_f64.ln(), "te finite ratio");

        // MI/CMI: ln(numerator / denominator), no sanitisation.
        let local = OutputRequest::LocalAndGlobal;
        let global = OutputRequest::GlobalOnly;
        let zero_num =
            finish_ratio_log(Array1::from(vec![0.0]), &Array1::from(vec![1.0]), local).unwrap();
        assert_eq!(zero_num.local.as_ref().unwrap()[0], f64::NEG_INFINITY);
        assert_eq!(zero_num.global, f64::NEG_INFINITY);
        let inf_num =
            finish_ratio_log(Array1::from(vec![1.0]), &Array1::from(vec![0.0]), local).unwrap();
        assert_eq!(inf_num.local.as_ref().unwrap()[0], f64::INFINITY);
        assert_eq!(inf_num.global, f64::INFINITY);
        let nan_num =
            finish_ratio_log(Array1::from(vec![0.0]), &Array1::from(vec![0.0]), local).unwrap();
        assert!(nan_num.local.as_ref().unwrap()[0].is_nan());
        assert!(nan_num.global.is_nan());
        let ratio = finish_ratio_log(
            Array1::from(vec![6.0, 8.0]),
            &Array1::from(vec![2.0, 2.0]),
            local,
        )
        .unwrap();
        assert_scalar_close(ratio.local.as_ref().unwrap()[0], 3.0_f64.ln(), "ratio 0");
        assert_scalar_close(ratio.local.as_ref().unwrap()[1], 4.0_f64.ln(), "ratio 1");
        assert_scalar_close(
            ratio.global,
            0.5 * (3.0_f64.ln() + 4.0_f64.ln()),
            "ratio mean",
        );
        let ratio_global = finish_ratio_log(
            Array1::from(vec![6.0, 8.0]),
            &Array1::from(vec![2.0, 2.0]),
            global,
        )
        .unwrap();
        assert!(ratio_global.local.is_none());
        assert_scalar_close(ratio_global.global, ratio.global, "ratio global-only");

        // TE/CTE helper maps the same zero/inf/nan cases to 0.
        let sanitized = finish_sanitized_log(
            Array1::from(vec![0.0, 1.0, 0.0, 6.0]),
            &Array1::from(vec![1.0, 0.0, 0.0, 2.0]),
            local,
        )
        .unwrap();
        assert_eq!(
            sanitized.local.as_ref().unwrap().as_slice().unwrap(),
            &[0.0, 0.0, 0.0, 3.0_f64.ln()]
        );
        assert_scalar_close(sanitized.global, 3.0_f64.ln() / 4.0, "sanitized mean");
        let sanitized_global = finish_sanitized_log(
            Array1::from(vec![0.0, 1.0, 0.0, 6.0]),
            &Array1::from(vec![1.0, 0.0, 0.0, 2.0]),
            global,
        )
        .unwrap();
        assert!(sanitized_global.local.is_none());
    }

    #[test]
    fn runtime_force_cpu_config_propagates_to_engine() {
        let data = ndarray::Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 2.0, 3.0]).unwrap();
        let plan = ColumnPlan::from_views(&[data.view()], data.nrows());
        let forced = KernelConfig::box_kernel(1.0).unwrap().with_force_cpu(true);
        let space = build_const_space::<1>(&plan, &forced).unwrap();
        assert!(space.estimator.force_cpu);
        let default = KernelConfig::box_kernel(1.0).unwrap();
        let space = build_const_space::<1>(&plan, &default).unwrap();
        assert!(!space.estimator.force_cpu);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn worker_policy_scoped_pools_are_cached_and_serial_is_one_thread() {
        use std::sync::Arc;

        let serial_threads =
            run_worker_policy(WorkerPolicy::Serial, || Ok(rayon::current_num_threads())).unwrap();
        assert_eq!(serial_threads, 1, "Serial must force a one-thread pool");
        let threads_one =
            run_worker_policy(
                WorkerPolicy::Threads(1),
                || Ok(rayon::current_num_threads()),
            )
            .unwrap();
        assert_eq!(threads_one, 1, "Threads(1) must behave as serial");
        let threads_two =
            run_worker_policy(
                WorkerPolicy::Threads(2),
                || Ok(rayon::current_num_threads()),
            )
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
    fn worker_policy_and_config_validation() {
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
            KernelConfig::box_kernel(0.0),
            Err(KernelError::InvalidBandwidth { .. })
        ));
        assert!(matches!(
            KernelConfig::gaussian(1.0)
                .unwrap()
                .with_eigen_threshold(f64::NAN),
            Err(KernelError::InvalidEigenThreshold { .. })
        ));
        assert!(matches!(
            KernelConfig::box_kernel(1.0)
                .unwrap()
                .with_eigen_threshold(f64::INFINITY),
            Err(KernelError::InvalidEigenThreshold { .. })
        ));
    }
}
