// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Discrete Estimators
//!
//! This module implements estimators for Shannon entropy and derived measures
//! (Mutual Information, Transfer Entropy) for discrete/categorical data.
//!
//! ## Theory
//!
//! Discrete estimators use frequency counts (histograms) to estimate probabilities
//! and then compute information measures. The most basic is the Maximum Likelihood
//! Estimator (MLE):
//!
//! $$\hat{H} = -\sum_{i=1}^{K} \hat{p}_i \log \hat{p}_i, \quad \hat{p}_i = \frac{n_i}{N}$$
//!
//! where $n_i$ are counts of unique values, $N$ is total samples, and $K$ is number
//! of unique values (bins).
//!
//! ## Bias Correction
//!
//! Discrete estimators are notoriously biased for small sample sizes. This module
//! provides several bias-corrected variants:
//!
//! - **Miller-Madow**: Adds a simple correction term $(K-1)/(2N)$.
//! - **Grassberger**: Uses digamma functions to reduce bias in small samples.
//! - **Shrinkage (James-Stein)**: Regularizes probability estimates toward a uniform distribution.
//! - **Chao-Shen**: Uses coverage estimation to account for unobserved states.
//! - **NSB (Nemenman-Shafee-Bialek)**: A Bayesian estimator using a mixture of Dirichlet priors,
//!   designed for extremely undersampled data.
//!
//! ## Measures Implemented
//!
//! This module provides generic wrappers that can take *any* of the discrete entropy
//! estimators listed above and use them to compute:
//!
//! - **Mutual Information**: $I(X; Y) = H(X) + H(Y) - H(X, Y)$
//! - **Conditional MI**: $I(X; Y | Z) = H(X, Z) + H(Y, Z) - H(X, Y, Z) - H(Z)$
//! - **Transfer Entropy**: $T(X \to Y) = I(X_{\mathrm{past}}; Y_{\mathrm{future}} | Y_{\mathrm{past}})$
//!
//! ## See Also
//! - [Discrete Entropy Guide](crate::guide::entropy::discrete) — Detailed comparison of estimators
//! - [Estimator Approaches](super) — Overview of all estimation techniques
//!
//! ## References
//!
//! - [Grassberger, 1988](crate::guide::references#grassberger1988)
//! - [Hausser & Strimmer, 2009](crate::guide::references#hausser2009)
//! - [Nemenman et al., 2002](crate::guide::references#nsb2002)

pub mod counts;
pub mod discrete_utils;
#[cfg(feature = "gpu")]
pub mod mle_gpu;

mod dense_cmi;
mod dense_mi;

pub use counts::{DiscreteCounts, DiscreteCountsError};
pub use dense_cmi::{DenseCmiBuilder, DenseCmiGlobal};
pub use dense_mi::{DenseMiBuilder, DenseMiGlobal};

pub mod ansb;
pub mod bayes;
pub mod bonachela;
pub mod chao_shen;
pub mod chao_wang_jost;
pub mod grassberger;
pub mod miller_madow;
pub mod mle;
pub mod nsb;
pub mod shrink;
pub mod zhang;

// Additional helpers
pub mod discrete_batch;

use crate::estimators::approaches::discrete::dense_cmi::DenseCmi;
use crate::estimators::approaches::discrete::dense_mi::DenseMi;
use crate::estimators::approaches::discrete::discrete_utils::{
    reduce_joint_space_compact, reduce_views_compact,
};
use crate::estimators::doc_macros::doc_snippets;
use crate::estimators::stats::{
    EffectiveValueMeasure, PreparedDraw, Resample, TestMethod, resample_1d_i32,
};
use crate::estimators::traits::{
    ConditionalMutualInformationEstimator, GlobalValue, LocalValues, MutualInformationEstimator,
    OptionalLocalValues,
};
use ndarray::{Array1, ArrayView1};
use rand::rngs::SmallRng;

/// Discrete Mutual Information estimator using the entropy-summation formula.
///
/// ## Theory
///
#[doc = doc_snippets!(mi_formula "Discrete", "", "")]
///
/// This estimator can wrap any discrete entropy estimator.
pub struct DiscreteMutualInformation<E> {
    inner: MiInner<E>,
}

/// Backing representation: generic per-space entropy estimators, or the dense
/// direct counts used by the MLE fast path.
enum MiInner<E> {
    Spaces { marginals: Vec<E>, joint: E },
    Dense(Box<DenseMi>),
}

impl<E> DiscreteMutualInformation<E> {
    pub fn new<F>(series: &[Array1<i32>], constructor: F) -> Self
    where
        F: Fn(Array1<i32>) -> E + Clone,
    {
        let marginals = series.iter().cloned().map(constructor.clone()).collect();
        let joint_codes = reduce_joint_space_compact(series);
        let joint = constructor(joint_codes);
        Self {
            inner: MiInner::Spaces { marginals, joint },
        }
    }

    /// Wrap a dense direct state as the estimator.
    pub(crate) fn from_dense(dense: DenseMi) -> Self {
        Self {
            inner: MiInner::Dense(Box::new(dense)),
        }
    }
}

impl DiscreteMutualInformation<crate::estimators::approaches::discrete::mle::DiscreteEntropy> {
    /// Fused MLE construction: dense direct counts when the joint alphabet is
    /// small, else the generic entropy-summation estimator.
    pub(crate) fn new_mle(series: &[Array1<i32>]) -> Self {
        let views: Vec<ArrayView1<i32>> = series.iter().map(|s| s.view()).collect();
        if let Some(dense) = DenseMi::new(&views) {
            return Self::from_dense(dense);
        }
        Self::new(
            series,
            crate::estimators::approaches::discrete::mle::DiscreteEntropy::new,
        )
    }
}

impl<E: GlobalValue> GlobalValue for DiscreteMutualInformation<E> {
    fn global_value(&self) -> f64 {
        match &self.inner {
            MiInner::Dense(dense) => dense.global_value(),
            MiInner::Spaces { marginals, joint } => {
                let h_marginals: f64 = marginals.iter().map(|m| m.global_value()).sum();
                // I(X1; ...; Xn) = sum H(Xi) - H(X1, ..., Xn)
                h_marginals - joint.global_value()
            }
        }
    }
}

impl<E: LocalValues> LocalValues for DiscreteMutualInformation<E> {
    fn local_values(&self) -> Array1<f64> {
        match &self.inner {
            MiInner::Dense(dense) => dense.local_values(),
            MiInner::Spaces { marginals, joint } => {
                let mut res = Array1::zeros(joint.local_values().len());
                for m in marginals {
                    res += &m.local_values();
                }
                res -= &joint.local_values();
                res
            }
        }
    }
}

impl<E: OptionalLocalValues> OptionalLocalValues for DiscreteMutualInformation<E> {
    fn supports_local(&self) -> bool {
        match &self.inner {
            MiInner::Dense(_) => true,
            MiInner::Spaces { marginals, joint } => {
                joint.supports_local() && marginals.iter().all(|m| m.supports_local())
            }
        }
    }

    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        match &self.inner {
            MiInner::Dense(dense) => Ok(dense.local_values()),
            MiInner::Spaces { marginals, joint } => {
                if !self.supports_local() {
                    return Err(
                        "One or more underlying entropy estimators do not support local values.",
                    );
                }
                let mut res = marginals[0].local_values_opt()?;
                for m in &marginals[1..] {
                    res += &m.local_values_opt()?;
                }
                res -= &joint.local_values_opt()?;
                // i(x,y) = h(x) + h(y) - h(x,y)
                Ok(res)
            }
        }
    }
}

impl<E: GlobalValue + OptionalLocalValues> MutualInformationEstimator
    for DiscreteMutualInformation<E>
{
}

/// Internal: a discrete entropy estimator that retains its raw symbols and can
/// be rebuilt with a new sequence, so statistical resampling can permute the
/// source without storing a (non-`Send`) boxed constructor.
pub(crate) trait ResampleData {
    /// The raw symbol sequence (present for `new`-built estimators).
    fn raw_data(&self) -> &Array1<i32>;
    /// Rebuild with the same parameters but a new symbol sequence.
    fn with_data(&self, data: Array1<i32>) -> Self;
}

impl<E: ResampleData + GlobalValue + Sync> Resample for DiscreteMutualInformation<E> {
    fn resampled(&self, method: TestMethod, rng: &mut SmallRng) -> Self {
        match &self.inner {
            MiInner::Spaces { marginals, joint } => {
                let mut series: Vec<Array1<i32>> =
                    marginals.iter().map(|m| m.raw_data().clone()).collect();
                series[0] = resample_1d_i32(&series[0], method, rng);
                let new_joint = joint.with_data(reduce_joint_space_compact(&series));
                // Rebuild every marginal from the possibly resampled series.
                // Under permutation this is value-identical (the multiset is
                // unchanged), but bootstrap must not reuse the old source
                // marginal.
                let new_marginals = marginals
                    .iter()
                    .zip(series.iter())
                    .map(|(m, s)| m.with_data(s.clone()))
                    .collect();
                Self {
                    inner: MiInner::Spaces {
                        marginals: new_marginals,
                        joint: new_joint,
                    },
                }
            }
            MiInner::Dense(dense) => {
                let mut cols = dense.columns();
                cols[0] = resample_1d_i32(&cols[0], method, rng);
                let refs: Vec<&[i32]> = cols.iter().map(|c| c.as_slice().unwrap()).collect();
                let new_dense =
                    DenseMi::from_columns(&refs, None).expect("resampled dense MI is small");
                Self {
                    inner: MiInner::Dense(Box::new(new_dense)),
                }
            }
        }
    }

    fn prepared(&self, method: TestMethod) -> Option<PreparedDraw<'_>> {
        if let MiInner::Spaces { marginals, joint } = &self.inner {
            // The per-variable marginals are invariant under any reordering of
            // the source (permutation, block permutation, circular shift), so
            // their entropies are computed once; only the joint is rebuilt per
            // draw. These caches are not valid for with-replacement bootstrap,
            // which changes the source marginal.
            let h_marginals: f64 = marginals.iter().map(|m| m.global_value()).sum();
            let series: Vec<Array1<i32>> = marginals.iter().map(|m| m.raw_data().clone()).collect();
            Some(Box::new(move |_i, rng| {
                let mut permuted = series.clone();
                permuted[0] = resample_1d_i32(&permuted[0], method, rng);
                h_marginals
                    - joint
                        .with_data(reduce_joint_space_compact(&permuted))
                        .global_value()
            }))
        } else {
            None
        }
    }
}

/// Discrete Conditional Mutual Information estimator using the entropy-summation formula.
///
/// ## Theory
///
#[doc = doc_snippets!(cmi_formula "Discrete", "", "")]
pub struct DiscreteConditionalMutualInformation<E> {
    inner: CmiInner<E>,
    /// Raw input series, retained for the generic (`Spaces`) path so the source
    /// can be permuted for significance testing. Empty for the dense path, which
    /// rebuilds from its own columns.
    data: Vec<Array1<i32>>,
    /// Raw conditioning series (generic path; empty for the dense path).
    cond: Array1<i32>,
}

/// Backing representation: generic per-space entropy estimators, or the dense
/// direct counts used by the MLE fast path.
enum CmiInner<E> {
    Spaces {
        marginal_conds: Vec<E>,
        joint_cond: E,
        cond_only: E,
    },
    Dense(Box<DenseCmi>),
}

impl<E> DiscreteConditionalMutualInformation<E> {
    pub fn new<F>(series: &[Array1<i32>], cond: &Array1<i32>, constructor: F) -> Self
    where
        F: Fn(Array1<i32>) -> E + Clone,
    {
        // I(X; Y | Z) = H(X, Z) + H(Y, Z) - H(X, Y, Z) - H(Z)
        // General: I(X1; ...; Xn | Z) = sum H(Xi, Z) - H(X1, ..., Xn, Z) - (n-1)H(Z)

        // Reduce straight over borrowed views: cloning each series per
        // marginal (and the whole stack for the joint) showed up as ~19% of
        // discrete TE wall time in profiler scans.
        let mut cond_view_stack: Vec<ArrayView1<i32>> = series.iter().map(|s| s.view()).collect();
        cond_view_stack.push(cond.view());

        let marginal_conds = (0..series.len())
            .map(|i| {
                let pair = [series[i].view(), cond.view()];
                let joint_xz = reduce_views_compact(&pair);
                constructor.clone()(joint_xz)
            })
            .collect();

        let joint_all_codes = reduce_views_compact(&cond_view_stack);
        let joint_cond = constructor.clone()(joint_all_codes);

        let cond_only = constructor(cond.clone());

        Self {
            inner: CmiInner::Spaces {
                marginal_conds,
                joint_cond,
                cond_only,
            },
            data: series.to_vec(),
            cond: cond.clone(),
        }
    }
}

impl
    DiscreteConditionalMutualInformation<
        crate::estimators::approaches::discrete::mle::DiscreteEntropy,
    >
{
    /// Fused MLE construction from already-reduced code columns.
    ///
    /// Uses the dense direct path when the joint alphabet is small (one
    /// counting pass, no per-space entropy/dataset maps); otherwise falls back
    /// to the generic entropy-summation estimator.
    pub(crate) fn new_mle(series: &[Array1<i32>], cond: &Array1<i32>) -> Self {
        let views: Vec<ArrayView1<i32>> = series.iter().map(|s| s.view()).collect();
        Self::new_mle_views(&views, cond.view())
    }

    pub(crate) fn new_mle_views(series: &[ArrayView1<i32>], cond: ArrayView1<i32>) -> Self {
        use crate::estimators::approaches::discrete::mle::DiscreteEntropy;

        let groups: Vec<&[ArrayView1<i32>]> = series.iter().map(std::slice::from_ref).collect();
        let cond_group = std::slice::from_ref(&cond);
        if let Some(dense) = DenseCmi::new(&groups, cond_group) {
            return Self::from_dense(dense);
        }
        // Large alphabet: generic engine. Own the views so the estimator is
        // self-contained.
        let owned: Vec<Array1<i32>> = series.iter().map(|v| v.to_owned()).collect();
        Self::new(&owned, &cond.to_owned(), DiscreteEntropy::new)
    }
}

impl<E> DiscreteConditionalMutualInformation<E> {
    /// Wrap a dense direct state as the estimator.
    pub(crate) fn from_dense(dense: DenseCmi) -> Self {
        Self {
            inner: CmiInner::Dense(Box::new(dense)),
            data: Vec::new(),
            cond: Array1::zeros(0),
        }
    }
}

impl<E: ResampleData + GlobalValue + Sync> Resample for DiscreteConditionalMutualInformation<E> {
    fn resampled(&self, method: TestMethod, rng: &mut SmallRng) -> Self {
        match &self.inner {
            CmiInner::Spaces { .. } => {
                let mut data = self.data.clone();
                data[0] = resample_1d_i32(&data[0], method, rng);
                self.rebuild_from_codes(&data, &self.cond)
                    .expect("spaces CMI rebuilds from codes")
            }
            CmiInner::Dense(dense) => {
                let var_cols = dense.var_cols().to_vec();
                let mut cols = dense.columns();
                for &c in &var_cols[0] {
                    cols[c] = resample_1d_i32(&cols[c], method, rng);
                }
                let refs: Vec<&[i32]> = cols.iter().map(|c| c.as_slice().unwrap()).collect();
                let new_dense = DenseCmi::from_columns(&refs, &var_cols, None)
                    .expect("resampled dense CMI is small");
                Self {
                    inner: CmiInner::Dense(Box::new(new_dense)),
                    data: Vec::new(),
                    cond: Array1::zeros(0),
                }
            }
        }
    }

    fn prepared(&self, method: TestMethod) -> Option<PreparedDraw<'_>> {
        if let CmiInner::Spaces {
            marginal_conds,
            joint_cond,
            cond_only,
        } = &self.inner
        {
            // `H(Xi, Z)` for `i >= 1` and `H(Z)` are invariant under a
            // reordering of the source; only `H(X0, Z)` and the joint change.
            let n = marginal_conds.len() as f64;
            let invariant: f64 = marginal_conds[1..].iter().map(|m| m.global_value()).sum();
            let h_cond = cond_only.global_value();
            let marginal0 = &marginal_conds[0];
            let joint = joint_cond;
            let data = self.data.clone();
            let cond = self.cond.clone();
            Some(Box::new(move |_i, rng| {
                let mut permuted = data.clone();
                permuted[0] = resample_1d_i32(&permuted[0], method, rng);
                let pair = [permuted[0].view(), cond.view()];
                let h_m0 = marginal0
                    .with_data(reduce_views_compact(&pair))
                    .global_value();
                let mut stack: Vec<ArrayView1<i32>> = permuted.iter().map(|s| s.view()).collect();
                stack.push(cond.view());
                let h_joint = joint.with_data(reduce_views_compact(&stack)).global_value();
                h_m0 + invariant - h_joint - (n - 1.0) * h_cond
            }))
        } else {
            None
        }
    }
}

#[allow(private_bounds)]
impl<E: ResampleData> DiscreteConditionalMutualInformation<E> {
    /// Rebuild the generic `Spaces` representation from per-variable code
    /// columns, keeping every entropy estimator's parameters. Returns `None` for
    /// the dense representation, which callers rebuild from its own columns.
    pub(crate) fn rebuild_from_codes(
        &self,
        series: &[Array1<i32>],
        cond: &Array1<i32>,
    ) -> Option<Self> {
        if let CmiInner::Spaces {
            marginal_conds,
            joint_cond,
            cond_only,
        } = &self.inner
        {
            let new_marginals = (0..series.len())
                .map(|i| {
                    let pair = [series[i].view(), cond.view()];
                    marginal_conds[i].with_data(reduce_views_compact(&pair))
                })
                .collect();
            let mut stack: Vec<ArrayView1<i32>> = series.iter().map(|s| s.view()).collect();
            stack.push(cond.view());
            let new_joint = joint_cond.with_data(reduce_views_compact(&stack));
            let new_cond = cond_only.with_data(cond_only.raw_data().clone());
            Some(Self {
                inner: CmiInner::Spaces {
                    marginal_conds: new_marginals,
                    joint_cond: new_joint,
                    cond_only: new_cond,
                },
                data: series.to_vec(),
                cond: cond.clone(),
            })
        } else {
            None
        }
    }
}

impl<E: GlobalValue> GlobalValue for DiscreteConditionalMutualInformation<E> {
    fn global_value(&self) -> f64 {
        match &self.inner {
            CmiInner::Dense(dense) => dense.global_value(),
            CmiInner::Spaces {
                marginal_conds,
                joint_cond,
                cond_only,
            } => {
                let n = marginal_conds.len() as f64;
                let sum_h_xz: f64 = marginal_conds.iter().map(|m| m.global_value()).sum();
                sum_h_xz - joint_cond.global_value() - (n - 1.0) * cond_only.global_value()
            }
        }
    }
}

impl<E: LocalValues> LocalValues for DiscreteConditionalMutualInformation<E> {
    fn local_values(&self) -> Array1<f64> {
        match &self.inner {
            CmiInner::Dense(dense) => dense.local_values(),
            CmiInner::Spaces {
                marginal_conds,
                joint_cond,
                cond_only,
            } => {
                let n = marginal_conds.len() as f64;
                let mut res = Array1::zeros(joint_cond.local_values().len());
                for m in marginal_conds {
                    res += &m.local_values();
                }
                res -= &joint_cond.local_values();
                res -= &((n - 1.0) * cond_only.local_values());
                res
            }
        }
    }
}

impl<E: OptionalLocalValues> OptionalLocalValues for DiscreteConditionalMutualInformation<E> {
    fn supports_local(&self) -> bool {
        match &self.inner {
            CmiInner::Dense(_) => true,
            CmiInner::Spaces {
                marginal_conds,
                joint_cond,
                cond_only,
            } => {
                joint_cond.supports_local()
                    && cond_only.supports_local()
                    && marginal_conds.iter().all(|m| m.supports_local())
            }
        }
    }

    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        match &self.inner {
            CmiInner::Dense(dense) => Ok(dense.local_values()),
            CmiInner::Spaces {
                marginal_conds,
                joint_cond,
                cond_only,
            } => {
                if !joint_cond.supports_local()
                    || !cond_only.supports_local()
                    || !marginal_conds.iter().all(|m| m.supports_local())
                {
                    return Err(
                        "One or more underlying entropy estimators do not support local values.",
                    );
                }
                let n = marginal_conds.len() as f64;
                let mut res = marginal_conds[0].local_values_opt()?;
                for m in &marginal_conds[1..] {
                    res += &m.local_values_opt()?;
                }
                res -= &joint_cond.local_values_opt()?;
                res -= &((n - 1.0) * cond_only.local_values_opt()?);
                Ok(res)
            }
        }
    }
}

impl<E: GlobalValue + OptionalLocalValues> ConditionalMutualInformationEstimator
    for DiscreteConditionalMutualInformation<E>
{
}

/// Discrete Transfer Entropy estimator using the entropy-summation formula (via CMI).
///
/// ## Theory
///
#[doc = doc_snippets!(te_formula "Discrete", "", "")]
pub struct DiscreteTransferEntropy<E> {
    inner: DiscreteConditionalMutualInformation<E>,
    /// Raw source series, retained for resampling (see `estimators::stats`).
    source: Array1<i32>,
    dest: Array1<i32>,
    src_hist_len: usize,
    dest_hist_len: usize,
    step_size: usize,
}

impl<E> DiscreteTransferEntropy<E> {
    pub fn new<F>(
        source: &Array1<i32>,
        destination: &Array1<i32>,
        src_hist_len: usize,
        dest_hist_len: usize,
        step_size: usize,
        constructor: F,
    ) -> Self
    where
        F: Fn(Array1<i32>) -> E + Clone,
    {
        use crate::estimators::approaches::discrete::discrete_utils::reduce_hist_columns_compact;
        use crate::estimators::utils::te_slicing::te_embedding_views;

        // Zero-copy strided views instead of materialising three intermediate
        // arrays that were only ever reduced column-wise.
        let views = te_embedding_views(source, destination, src_hist_len, dest_hist_len, step_size);

        let src_past_codes = reduce_hist_columns_compact(views.src_past_cols.iter().copied());
        let dest_past_codes = reduce_hist_columns_compact(views.dest_past_cols.iter().copied());
        let dest_future_flat = views.dest_future.to_owned();

        // TE(X -> Y) = I(X_past; Y_next | Y_past)
        let inner = DiscreteConditionalMutualInformation::new(
            &[src_past_codes, dest_future_flat],
            &dest_past_codes,
            constructor,
        );
        Self {
            inner,
            source: source.clone(),
            dest: destination.clone(),
            src_hist_len,
            dest_hist_len,
            step_size,
        }
    }
}

impl<E: GlobalValue> GlobalValue for DiscreteTransferEntropy<E> {
    fn global_value(&self) -> f64 {
        self.inner.global_value()
    }
}

impl<E: LocalValues> LocalValues for DiscreteTransferEntropy<E> {
    fn local_values(&self) -> Array1<f64> {
        self.inner.local_values()
    }
}

impl DiscreteTransferEntropy<crate::estimators::approaches::discrete::mle::DiscreteEntropy> {
    /// Fused MLE construction: one counting pass per information space, no
    /// intermediate dense-code recounting. Numerics identical to
    /// [`DiscreteTransferEntropy::new`] with an MLE constructor up to
    /// floating-point summation order.
    pub(crate) fn new_mle(
        source: &Array1<i32>,
        destination: &Array1<i32>,
        src_hist_len: usize,
        dest_hist_len: usize,
        step_size: usize,
    ) -> Self {
        use crate::estimators::approaches::discrete::discrete_utils::reduce_hist_columns_compact;
        use crate::estimators::approaches::discrete::mle::DiscreteEntropy;
        use crate::estimators::utils::te_slicing::te_embedding_views;

        let views = te_embedding_views(source, destination, src_hist_len, dest_hist_len, step_size);

        // One fused pass over the raw columns: the source history (a column
        // group) and Y_t are the variables, Y_past the condition.
        let series: [&[ArrayView1<i32>]; 2] = [
            &views.src_past_cols,
            std::slice::from_ref(&views.dest_future),
        ];
        if let Some(dense) = DenseCmi::new(&series, &views.dest_past_cols) {
            return Self {
                inner: DiscreteConditionalMutualInformation::from_dense(dense),
                source: source.clone(),
                dest: destination.clone(),
                src_hist_len,
                dest_hist_len,
                step_size,
            };
        }
        // Large joint: reduce histories to codes and use the generic engine.
        let src_past = reduce_hist_columns_compact(views.src_past_cols.iter().copied());
        let dest_past = reduce_hist_columns_compact(views.dest_past_cols.iter().copied());
        let inner = DiscreteConditionalMutualInformation::new(
            &[src_past, views.dest_future.to_owned()],
            &dest_past,
            DiscreteEntropy::new,
        );
        Self {
            inner,
            source: source.clone(),
            dest: destination.clone(),
            src_hist_len,
            dest_hist_len,
            step_size,
        }
    }
}

impl<E: OptionalLocalValues> OptionalLocalValues for DiscreteTransferEntropy<E> {
    fn supports_local(&self) -> bool {
        self.inner.supports_local()
    }

    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        self.inner.local_values_opt()
    }
}

impl<E: ResampleData + GlobalValue + Sync> Resample for DiscreteTransferEntropy<E> {
    fn resampled(&self, method: TestMethod, rng: &mut SmallRng) -> Self {
        use crate::estimators::approaches::discrete::discrete_utils::reduce_hist_columns_compact;
        use crate::estimators::utils::te_slicing::te_embedding_views;

        let source = resample_1d_i32(&self.source, method, rng);
        let views = te_embedding_views(
            &source,
            &self.dest,
            self.src_hist_len,
            self.dest_hist_len,
            self.step_size,
        );
        let inner = {
            let src_past = reduce_hist_columns_compact(views.src_past_cols.iter().copied());
            let dest_past = reduce_hist_columns_compact(views.dest_past_cols.iter().copied());
            let dest_future = views.dest_future.to_owned();
            self.inner
                .rebuild_from_codes(&[src_past, dest_future], &dest_past)
                .unwrap_or_else(|| {
                    let series: [&[ArrayView1<i32>]; 2] = [
                        &views.src_past_cols,
                        std::slice::from_ref(&views.dest_future),
                    ];
                    let dense = DenseCmi::new(&series, &views.dest_past_cols)
                        .expect("resampled dense TE is small");
                    DiscreteConditionalMutualInformation::from_dense(dense)
                })
        };
        Self {
            inner,
            source,
            dest: self.dest.clone(),
            src_hist_len: self.src_hist_len,
            dest_hist_len: self.dest_hist_len,
            step_size: self.step_size,
        }
    }
    fn prepared(&self, method: TestMethod) -> Option<PreparedDraw<'_>> {
        use crate::estimators::approaches::discrete::discrete_utils::reduce_hist_columns_compact;
        use crate::estimators::utils::te_slicing::te_embedding_views;

        if let CmiInner::Spaces {
            marginal_conds,
            joint_cond,
            cond_only,
        } = &self.inner.inner
        {
            // Inner CMI: series = [X_past, Y_future], cond = Y_past. Under a
            // reordering of the source only the X_past terms change, so
            // `H(Y_future, Y_past)` and `H(Y_past)` are cached.
            let invariant = marginal_conds[1].global_value();
            let h_cond = cond_only.global_value();
            let marginal0 = &marginal_conds[0];
            let joint = joint_cond;
            let source = self.source.clone();
            let dest = self.dest.clone();
            let (src_hist, dest_hist, step) =
                (self.src_hist_len, self.dest_hist_len, self.step_size);
            Some(Box::new(move |_i, rng| {
                let permuted = resample_1d_i32(&source, method, rng);
                let views = te_embedding_views(&permuted, &dest, src_hist, dest_hist, step);
                let src_past = reduce_hist_columns_compact(views.src_past_cols.iter().copied());
                let dest_past = reduce_hist_columns_compact(views.dest_past_cols.iter().copied());
                let dest_future = views.dest_future.to_owned();
                let pair = [src_past.view(), dest_past.view()];
                let h_m0 = marginal0
                    .with_data(reduce_views_compact(&pair))
                    .global_value();
                let stack: Vec<ArrayView1<i32>> =
                    vec![src_past.view(), dest_future.view(), dest_past.view()];
                let h_joint = joint.with_data(reduce_views_compact(&stack)).global_value();
                h_m0 + invariant - h_joint - h_cond
            }))
        } else {
            None
        }
    }
}

impl<E: ResampleData + GlobalValue + Sync> EffectiveValueMeasure for DiscreteTransferEntropy<E> {}

/// Discrete Conditional Transfer Entropy estimator using the entropy-summation formula (via CMI).
///
/// ## Theory
///
#[doc = doc_snippets!(cte_formula "Discrete", "", "")]
pub struct DiscreteConditionalTransferEntropy<E> {
    inner: DiscreteConditionalMutualInformation<E>,
    /// Raw inputs, retained for resampling (see `estimators::stats`).
    source: Array1<i32>,
    dest: Array1<i32>,
    cond: Array1<i32>,
    src_hist_len: usize,
    dest_hist_len: usize,
    cond_hist_len: usize,
    step_size: usize,
}

impl<E> DiscreteConditionalTransferEntropy<E> {
    #[allow(clippy::too_many_arguments)]
    pub fn new<F>(
        source: &Array1<i32>,
        destination: &Array1<i32>,
        condition: &Array1<i32>,
        src_hist_len: usize,
        dest_hist_len: usize,
        cond_hist_len: usize,
        step_size: usize,
        constructor: F,
    ) -> Self
    where
        F: Fn(Array1<i32>) -> E + Clone,
    {
        use crate::estimators::approaches::discrete::discrete_utils::{
            reduce_hist_columns_compact, reduce_joint_space_compact,
        };
        use crate::estimators::utils::te_slicing::cte_embedding_views;

        let views = cte_embedding_views(
            source,
            destination,
            condition,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        );

        let src_past_codes = reduce_hist_columns_compact(views.src_past_cols.iter().copied());
        let dest_past_codes = reduce_hist_columns_compact(views.dest_past_cols.iter().copied());
        let cond_past_codes = reduce_hist_columns_compact(views.cond_past_cols.iter().copied());
        let dest_future_flat = views.dest_future.to_owned();

        // CTE(X -> Y | Z) = I(X_past; Y_next | Y_past, Z_past)
        let joint_cond_codes = reduce_joint_space_compact(&[dest_past_codes, cond_past_codes]);

        let inner = DiscreteConditionalMutualInformation::new(
            &[src_past_codes, dest_future_flat],
            &joint_cond_codes,
            constructor,
        );
        Self {
            inner,
            source: source.clone(),
            dest: destination.clone(),
            cond: condition.clone(),
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        }
    }
}

impl<E: GlobalValue> GlobalValue for DiscreteConditionalTransferEntropy<E> {
    fn global_value(&self) -> f64 {
        self.inner.global_value()
    }
}

impl<E: LocalValues> LocalValues for DiscreteConditionalTransferEntropy<E> {
    fn local_values(&self) -> Array1<f64> {
        self.inner.local_values()
    }
}

impl
    DiscreteConditionalTransferEntropy<
        crate::estimators::approaches::discrete::mle::DiscreteEntropy,
    >
{
    /// Fused MLE construction for conditional transfer entropy; see
    /// [`DiscreteTransferEntropy::new_mle`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_mle(
        source: &Array1<i32>,
        destination: &Array1<i32>,
        condition: &Array1<i32>,
        src_hist_len: usize,
        dest_hist_len: usize,
        cond_hist_len: usize,
        step_size: usize,
    ) -> Self {
        use crate::estimators::approaches::discrete::discrete_utils::{
            reduce_hist_columns_compact, reduce_joint_space_compact,
        };
        use crate::estimators::approaches::discrete::mle::DiscreteEntropy;
        use crate::estimators::utils::te_slicing::cte_embedding_views;

        let views = cte_embedding_views(
            source,
            destination,
            condition,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        );

        // Fused pass: X_past and Y_t are the variables; the condition group is
        // (Y_past, Z_past). No separate history reduction or Z' packing.
        let mut cond_cols: Vec<ArrayView1<i32>> = views.dest_past_cols.clone();
        cond_cols.extend(views.cond_past_cols.iter().copied());
        let series: [&[ArrayView1<i32>]; 2] = [
            &views.src_past_cols,
            std::slice::from_ref(&views.dest_future),
        ];
        if let Some(dense) = DenseCmi::new(&series, &cond_cols) {
            return Self {
                inner: DiscreteConditionalMutualInformation::from_dense(dense),
                source: source.clone(),
                dest: destination.clone(),
                cond: condition.clone(),
                src_hist_len,
                dest_hist_len,
                cond_hist_len,
                step_size,
            };
        }
        // Large joint: reduce histories to codes and use the generic engine.
        let src_past = reduce_hist_columns_compact(views.src_past_cols.iter().copied());
        let dest_past = reduce_hist_columns_compact(views.dest_past_cols.iter().copied());
        let cond_past = reduce_hist_columns_compact(views.cond_past_cols.iter().copied());
        let joint_cond = reduce_joint_space_compact(&[dest_past, cond_past]);
        let inner = DiscreteConditionalMutualInformation::new(
            &[src_past, views.dest_future.to_owned()],
            &joint_cond,
            DiscreteEntropy::new,
        );
        Self {
            inner,
            source: source.clone(),
            dest: destination.clone(),
            cond: condition.clone(),
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        }
    }
}

impl<E: ResampleData + GlobalValue + Sync> Resample for DiscreteConditionalTransferEntropy<E> {
    fn resampled(&self, method: TestMethod, rng: &mut SmallRng) -> Self {
        use crate::estimators::approaches::discrete::discrete_utils::{
            reduce_hist_columns_compact, reduce_joint_space_compact,
        };
        use crate::estimators::utils::te_slicing::cte_embedding_views;

        let source = resample_1d_i32(&self.source, method, rng);
        let views = cte_embedding_views(
            &source,
            &self.dest,
            &self.cond,
            self.src_hist_len,
            self.dest_hist_len,
            self.cond_hist_len,
            self.step_size,
        );
        let inner = {
            let src_past = reduce_hist_columns_compact(views.src_past_cols.iter().copied());
            let dest_past = reduce_hist_columns_compact(views.dest_past_cols.iter().copied());
            let cond_past = reduce_hist_columns_compact(views.cond_past_cols.iter().copied());
            let joint_cond = reduce_joint_space_compact(&[dest_past, cond_past]);
            self.inner
                .rebuild_from_codes(&[src_past, views.dest_future.to_owned()], &joint_cond)
                .unwrap_or_else(|| {
                    let mut cond_cols: Vec<ArrayView1<i32>> = views.dest_past_cols.clone();
                    cond_cols.extend(views.cond_past_cols.iter().copied());
                    let series: [&[ArrayView1<i32>]; 2] = [
                        &views.src_past_cols,
                        std::slice::from_ref(&views.dest_future),
                    ];
                    let dense =
                        DenseCmi::new(&series, &cond_cols).expect("resampled dense CTE is small");
                    DiscreteConditionalMutualInformation::from_dense(dense)
                })
        };
        Self {
            inner,
            source,
            dest: self.dest.clone(),
            cond: self.cond.clone(),
            src_hist_len: self.src_hist_len,
            dest_hist_len: self.dest_hist_len,
            cond_hist_len: self.cond_hist_len,
            step_size: self.step_size,
        }
    }
    fn prepared(&self, method: TestMethod) -> Option<PreparedDraw<'_>> {
        use crate::estimators::approaches::discrete::discrete_utils::{
            reduce_hist_columns_compact, reduce_joint_space_compact,
        };
        use crate::estimators::utils::te_slicing::cte_embedding_views;

        if let CmiInner::Spaces {
            marginal_conds,
            joint_cond,
            cond_only,
        } = &self.inner.inner
        {
            // Inner CMI: series = [X_past, Y_future], cond = (Y_past, Z_past) as
            // a reduced code column. Only the X_past terms change, so
            // `H(Y_future, Y_past, Z_past)`, `H(Y_past, Z_past)` and the
            // conditioning code column are cached.
            let invariant = marginal_conds[1].global_value();
            let h_cond = cond_only.global_value();
            let views = cte_embedding_views(
                &self.source,
                &self.dest,
                &self.cond,
                self.src_hist_len,
                self.dest_hist_len,
                self.cond_hist_len,
                self.step_size,
            );
            let dest_past = reduce_hist_columns_compact(views.dest_past_cols.iter().copied());
            let cond_past = reduce_hist_columns_compact(views.cond_past_cols.iter().copied());
            let cond_codes = reduce_joint_space_compact(&[dest_past, cond_past]);
            let marginal0 = &marginal_conds[0];
            let joint = joint_cond;
            let source = self.source.clone();
            let dest = self.dest.clone();
            let cond = self.cond.clone();
            let (src_hist, dest_hist, cond_hist, step) = (
                self.src_hist_len,
                self.dest_hist_len,
                self.cond_hist_len,
                self.step_size,
            );
            Some(Box::new(move |_i, rng| {
                let permuted = resample_1d_i32(&source, method, rng);
                let views = cte_embedding_views(
                    &permuted, &dest, &cond, src_hist, dest_hist, cond_hist, step,
                );
                let src_past = reduce_hist_columns_compact(views.src_past_cols.iter().copied());
                let dest_future = views.dest_future.to_owned();
                let pair = [src_past.view(), cond_codes.view()];
                let h_m0 = marginal0
                    .with_data(reduce_views_compact(&pair))
                    .global_value();
                let stack: Vec<ArrayView1<i32>> =
                    vec![src_past.view(), dest_future.view(), cond_codes.view()];
                let h_joint = joint.with_data(reduce_views_compact(&stack)).global_value();
                h_m0 + invariant - h_joint - h_cond
            }))
        } else {
            None
        }
    }
}

impl<E: ResampleData + GlobalValue + Sync> EffectiveValueMeasure
    for DiscreteConditionalTransferEntropy<E>
{
}

impl<E: OptionalLocalValues> OptionalLocalValues for DiscreteConditionalTransferEntropy<E> {
    fn supports_local(&self) -> bool {
        self.inner.supports_local()
    }

    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        self.inner.local_values_opt()
    }
}
