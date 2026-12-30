use crate::estimators::doc_macros::doc_snippets;
// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::OnceLock;

use ndarray::Array1;
use rustc_hash::FxHashMap;

use crate::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use crate::estimators::approaches::discrete::mle::DiscreteEntropy;
use crate::estimators::approaches::discrete::{
    DiscreteConditionalMutualInformation, DiscreteConditionalTransferEntropy,
    DiscreteMutualInformation, DiscreteTransferEntropy,
};
use crate::estimators::approaches::ordinal::ordinal_utils::{
    OrdinalPatternKey, symbolize_series_compact, symbolize_series_simple_codes,
    symbolize_series_simple_keys, symbolize_series_u64,
};
use crate::estimators::traits::{
    ConditionalMutualInformationEstimator, ConditionalTransferEntropyEstimator, CrossEntropy,
    GlobalValue, JointEntropy, LocalValues, MutualInformationEstimator, OptionalLocalValues,
    ProbabilityMass, TransferEntropyEstimator,
};
use ndarray::s;

/// Ordinal (permutation) entropy estimator.
///
/// ## Theory
///
/// Ordinal entropy (Permutation Entropy) [Bandt & Pompe, 2002](crate::guide::references#bandt2002) is calculated by
/// symbolizing the time series into permutation patterns and computing the Shannon entropy
/// of their distribution:
///
/// $$H_{\\mathrm{ord}}(X) = -\sum_{p \in \mathcal{S}_d} \hat{P}(p) \log \hat{P}(p)$$
///
/// where $\mathcal{S}_d$ is the set of all $d!$ permutations of length $d$ (the `order`).
///
/// This estimator converts a 1D time series into ordinal patterns of order `m`.
/// Simple symbolization follows Python estimator precedence: order 1 constant
/// keys, exact single-window raw argsort keys, order 2 step-1 comparison
/// mapping, order 3 step-1 boolean mapping, then generic window argsort.
///
/// Internally the patterns are encoded as `i32` labels for the discrete entropy
/// engine. Pattern lengths up to 12 use raw Lehmer codes and longer patterns use
/// first-occurrence compact labels. Single-window cases need only one label.
/// `ProbabilityMass` instead exposes canonical [`OrdinalPatternKey`] values that
/// include the permutation length and exact pattern, so equal patterns merge
/// across series in JSD even when their first occurrence order differs. The
/// canonical map is computed lazily on first `pmf()` access from the retained
/// series. Single-window keys use the full-series permutation length, matching
/// Python tuple-key identity.
///
/// For generic symbolization with `stable = false`, windows up to 16 elements
/// match NumPy's default argsort tie order. Windows of 17 or more elements with
/// ties depend on NumPy's unstable tie order and are not guaranteed to match.
/// Single-window symbolization ignores `stable`, so that same >= 17 tie
/// limitation applies to both stability settings on the single-window path.
///
/// Local values correspond to -ln p(pattern_t) for each window t.
pub struct OrdinalEntropy {
    inner: DiscreteEntropy,
    pattern_pmf: OnceLock<FxHashMap<OrdinalPatternKey, f64>>,
    data: Array1<f64>,
    pub order: usize,
    pub step_size: usize,
    pub stable: bool,
}

impl CrossEntropy for OrdinalEntropy {
    /// Compute ordinal cross-entropy H(p||q) between two series using Python's
    /// generic ordinal symbolization path.
    ///
    /// Uses only the intersection of canonical supports. If the supports are
    /// disjoint, returns 0.0 to match Python cross-entropy semantics.
    fn cross_entropy(&self, other: &OrdinalEntropy) -> f64 {
        let p = generic_pattern_pmf(&self.data, self.order, self.step_size, self.stable);
        let q = generic_pattern_pmf(&other.data, other.order, other.step_size, other.stable);
        let mut h = 0.0_f64;
        for (key, p_probability) in p {
            if let Some(&q_probability) = q.get(&key)
                && p_probability > 0.0
                && q_probability > 0.0
            {
                h -= p_probability * q_probability.ln();
            }
        }
        h
    }
}

impl ProbabilityMass for OrdinalEntropy {
    type Key = OrdinalPatternKey;

    /// Canonical ordinal pattern distribution keyed by exact pattern identity.
    fn pmf(&self) -> FxHashMap<OrdinalPatternKey, f64> {
        self.pattern_pmf
            .get_or_init(|| {
                let keys = symbolize_series_simple_keys(
                    &self.data,
                    self.order,
                    self.step_size,
                    self.stable,
                );
                pattern_probabilities(&keys)
            })
            .clone()
    }
}

impl JointEntropy for OrdinalEntropy {
    type Source = Array1<f64>;
    type Params = (usize, usize, bool); // order, step_size, stable

    /// Compute joint ordinal entropy for multiple 1D series.
    /// Aligns windowed codes by truncating to the minimum length across series.
    fn joint_entropy(series_list: &[Self::Source], params: Self::Params) -> f64 {
        let (order, step_size, stable) = params;
        if series_list.is_empty() {
            return 0.0;
        }
        // Symbolize each series
        let mut code_arrays: Vec<Array1<i32>> = Vec::with_capacity(series_list.len());
        let mut min_len = usize::MAX;
        for s in series_list.iter() {
            let codes = symbolize_series_compact(s, order, step_size, stable);
            min_len = min_len.min(codes.len());
            code_arrays.push(codes);
        }
        if min_len == 0 {
            return 0.0;
        }
        // Truncate to min length to align windows
        for arr in code_arrays.iter_mut() {
            if arr.len() > min_len {
                let view = arr.slice(s![..min_len]).to_owned();
                *arr = view;
            }
        }
        // Reduce to joint compact space
        let joint_codes = reduce_joint_space_compact(&code_arrays);
        let disc = DiscreteEntropy::new(joint_codes);
        GlobalValue::global_value(&disc)
    }
}

/// Build normalized canonical pattern probabilities from per-window keys.
fn pattern_probabilities(keys: &[OrdinalPatternKey]) -> FxHashMap<OrdinalPatternKey, f64> {
    if keys.is_empty() {
        return FxHashMap::default();
    }
    let mut counts: FxHashMap<OrdinalPatternKey, usize> = FxHashMap::default();
    for key in keys {
        if let Some(count) = counts.get_mut(key) {
            *count += 1;
        } else {
            counts.insert(key.clone(), 1);
        }
    }
    let total = keys.len() as f64;
    counts
        .into_iter()
        .map(|(key, count)| (key, count as f64 / total))
        .collect()
}

/// Canonical probability map for Python's generic ordinal cross-entropy path.
fn generic_pattern_pmf(
    data: &Array1<f64>,
    order: usize,
    step_size: usize,
    stable: bool,
) -> FxHashMap<OrdinalPatternKey, f64> {
    let codes = symbolize_series_u64(data, order, step_size, stable);
    if codes.is_empty() {
        return FxHashMap::default();
    }
    let mut counts: FxHashMap<OrdinalPatternKey, usize> = FxHashMap::default();
    for &code in codes.iter() {
        let key = OrdinalPatternKey::from_lehmer(order, code);
        if let Some(count) = counts.get_mut(&key) {
            *count += 1;
        } else {
            counts.insert(key, 1);
        }
    }
    let total = codes.len() as f64;
    counts
        .into_iter()
        .map(|(key, count)| (key, count as f64 / total))
        .collect()
}

impl OrdinalEntropy {
    /// Build from a single 1D time series.
    ///
    /// Note: step size is fixed to 1 to match the Python estimator's current behavior.
    pub fn new(data: Array1<f64>, order: usize) -> Self {
        Self::new_with_step_and_stable(data, order, 1, true)
    }

    /// Build from a single 1D time series with a configurable step size (delay).
    /// Stable tie-handling is enabled to mirror Python behaviour.
    pub fn new_with_step(data: Array1<f64>, order: usize, step_size: usize) -> Self {
        Self::new_with_step_and_stable(data, order, step_size, true)
    }

    /// Build from a single 1D time series with configurable step size and stability.
    pub fn new_with_step_and_stable(
        data: Array1<f64>,
        order: usize,
        step_size: usize,
        stable: bool,
    ) -> Self {
        let codes = symbolize_series_simple_codes(&data, order, step_size, stable);
        let inner = DiscreteEntropy::new(codes);
        Self {
            inner,
            pattern_pmf: OnceLock::new(),
            data,
            order,
            step_size,
            stable,
        }
    }

    /// Compute joint ordinal entropy for multiple 1D series.
    /// Aligns windowed codes by truncating to the minimum length across series.
    #[deprecated(note = "Use JointEntropy::joint_entropy instead")]
    pub fn joint_entropy(
        series_list: &[Array1<f64>],
        order: usize,
        step_size: usize,
        stable: bool,
    ) -> f64 {
        <Self as JointEntropy>::joint_entropy(series_list, (order, step_size, stable))
    }

    /// Compute ordinal cross-entropy H(p||q) between two series' ordinal pattern distributions.
    /// Uses only the intersection of supports; if disjoint, returns 0.0 (parity with Python semantics).
    #[deprecated(note = "Use CrossEntropy::cross_entropy instead")]
    pub fn cross_entropy(
        x: &Array1<f64>,
        y: &Array1<f64>,
        order: usize,
        step_size: usize,
        stable: bool,
    ) -> f64 {
        let ex = Self::new_with_step_and_stable(x.clone(), order, step_size, stable);
        let ey = Self::new_with_step_and_stable(y.clone(), order, step_size, stable);
        ex.cross_entropy(&ey)
    }
}

impl GlobalValue for OrdinalEntropy {
    fn global_value(&self) -> f64 {
        self.inner.global_value()
    }
}

impl LocalValues for OrdinalEntropy {
    fn local_values(&self) -> Array1<f64> {
        self.inner.local_values()
    }
}

impl OptionalLocalValues for OrdinalEntropy {
    fn supports_local(&self) -> bool {
        true
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        self.inner.local_values_opt()
    }
}

/// Ordinal mutual information estimator.
///
/// ## Theory
///
#[doc = doc_snippets!(mi_formula "Ordinal", "_{\\mathrm{ord}}", " on permutation patterns")]
pub struct OrdinalMutualInformation {
    inner: DiscreteMutualInformation<DiscreteEntropy>,
    /// Raw input series, retained for resampling (see `estimators::stats`).
    pub series: Vec<Array1<f64>>,
    /// Symbolization order.
    pub order: usize,
    /// Symbolization step size.
    pub step_size: usize,
    /// Tie-handling stability flag.
    pub stable: bool,
}

impl OrdinalMutualInformation {
    pub fn new(series: &[Array1<f64>], order: usize, step_size: usize, stable: bool) -> Self {
        let code_arrays: Vec<Array1<i32>> = series
            .iter()
            .map(|s| symbolize_series_compact(s, order, step_size, stable))
            .collect();
        let inner = DiscreteMutualInformation::new(&code_arrays, DiscreteEntropy::new);
        Self {
            inner,
            series: series.to_vec(),
            order,
            step_size,
            stable,
        }
    }
}

impl GlobalValue for OrdinalMutualInformation {
    fn global_value(&self) -> f64 {
        self.inner.global_value()
    }
}

impl LocalValues for OrdinalMutualInformation {
    fn local_values(&self) -> Array1<f64> {
        self.inner.local_values()
    }
}

impl OptionalLocalValues for OrdinalMutualInformation {
    fn supports_local(&self) -> bool {
        self.inner.supports_local()
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        self.inner.local_values_opt()
    }
}

impl MutualInformationEstimator for OrdinalMutualInformation {}

/// Ordinal conditional mutual information estimator.
///
/// ## Theory
///
#[doc = doc_snippets!(cmi_formula "Ordinal", "_{\\mathrm{ord}}", " on permutation patterns")]
pub struct OrdinalConditionalMutualInformation {
    inner: DiscreteConditionalMutualInformation<DiscreteEntropy>,
    /// Raw input series, retained for resampling (see `estimators::stats`).
    pub series: Vec<Array1<f64>>,
    /// Raw conditioning series, retained for resampling.
    pub cond: Array1<f64>,
    /// Symbolization order.
    pub order: usize,
    /// Symbolization step size.
    pub step_size: usize,
    /// Tie-handling stability flag.
    pub stable: bool,
}

impl OrdinalConditionalMutualInformation {
    pub fn new(
        series: &[Array1<f64>],
        cond: &Array1<f64>,
        order: usize,
        step_size: usize,
        stable: bool,
    ) -> Self {
        let code_arrays: Vec<Array1<i32>> = series
            .iter()
            .map(|s| symbolize_series_compact(s, order, step_size, stable))
            .collect();
        let cond_codes = symbolize_series_compact(cond, order, step_size, stable);
        let inner = DiscreteConditionalMutualInformation::new(
            &code_arrays,
            &cond_codes,
            DiscreteEntropy::new,
        );
        Self {
            inner,
            series: series.to_vec(),
            cond: cond.clone(),
            order,
            step_size,
            stable,
        }
    }
}

impl GlobalValue for OrdinalConditionalMutualInformation {
    fn global_value(&self) -> f64 {
        self.inner.global_value()
    }
}

impl LocalValues for OrdinalConditionalMutualInformation {
    fn local_values(&self) -> Array1<f64> {
        self.inner.local_values()
    }
}

impl OptionalLocalValues for OrdinalConditionalMutualInformation {
    fn supports_local(&self) -> bool {
        self.inner.supports_local()
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        self.inner.local_values_opt()
    }
}

impl ConditionalMutualInformationEstimator for OrdinalConditionalMutualInformation {}

/// Ordinal transfer entropy estimator.
///
/// ## Theory
///
#[doc = doc_snippets!(te_formula "Ordinal", "_{\\mathrm{ord}}", " on permutation patterns")]
pub struct OrdinalTransferEntropy {
    inner: DiscreteTransferEntropy<DiscreteEntropy>,
    /// Raw source series, retained for resampling (see `estimators::stats`).
    pub source: Array1<f64>,
    /// Raw destination series, retained for resampling.
    pub dest: Array1<f64>,
    pub order: usize,
    pub src_hist_len: usize,
    pub dest_hist_len: usize,
    pub step_size: usize,
    pub stable: bool,
}

impl OrdinalTransferEntropy {
    pub fn new(
        source: &Array1<f64>,
        dest: &Array1<f64>,
        order: usize,
        src_hist_len: usize,
        dest_hist_len: usize,
        step_size: usize,
        stable: bool,
    ) -> Self {
        let src_codes = symbolize_series_compact(source, order, step_size, stable);
        let dest_codes = symbolize_series_compact(dest, order, step_size, stable);
        let inner = DiscreteTransferEntropy::new_mle(
            &src_codes,
            &dest_codes,
            src_hist_len,
            dest_hist_len,
            step_size,
        );
        Self {
            inner,
            source: source.clone(),
            dest: dest.clone(),
            order,
            src_hist_len,
            dest_hist_len,
            step_size,
            stable,
        }
    }
}

impl GlobalValue for OrdinalTransferEntropy {
    fn global_value(&self) -> f64 {
        self.inner.global_value()
    }
}

impl LocalValues for OrdinalTransferEntropy {
    fn local_values(&self) -> Array1<f64> {
        self.inner.local_values()
    }
}

impl OptionalLocalValues for OrdinalTransferEntropy {
    fn supports_local(&self) -> bool {
        self.inner.supports_local()
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        self.inner.local_values_opt()
    }
}

impl TransferEntropyEstimator for OrdinalTransferEntropy {}

/// Ordinal conditional transfer entropy estimator.
///
/// ## Theory
///
#[doc = doc_snippets!(cte_formula "Ordinal", "_{\\mathrm{ord}}", " on permutation patterns")]
pub struct OrdinalConditionalTransferEntropy {
    inner: DiscreteConditionalTransferEntropy<DiscreteEntropy>,
    /// Raw source series, retained for resampling (see `estimators::stats`).
    pub source: Array1<f64>,
    /// Raw destination series, retained for resampling.
    pub dest: Array1<f64>,
    /// Raw conditioning series, retained for resampling.
    pub cond: Array1<f64>,
    pub order: usize,
    pub src_hist_len: usize,
    pub dest_hist_len: usize,
    pub cond_hist_len: usize,
    pub step_size: usize,
    pub stable: bool,
}

impl OrdinalConditionalTransferEntropy {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source: &Array1<f64>,
        dest: &Array1<f64>,
        cond: &Array1<f64>,
        order: usize,
        src_hist_len: usize,
        dest_hist_len: usize,
        cond_hist_len: usize,
        step_size: usize,
        stable: bool,
    ) -> Self {
        let src_codes = symbolize_series_compact(source, order, step_size, stable);
        let dest_codes = symbolize_series_compact(dest, order, step_size, stable);
        let cond_codes = symbolize_series_compact(cond, order, step_size, stable);
        let inner = DiscreteConditionalTransferEntropy::new_mle(
            &src_codes,
            &dest_codes,
            &cond_codes,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        );
        Self {
            inner,
            source: source.clone(),
            dest: dest.clone(),
            cond: cond.clone(),
            order,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
            stable,
        }
    }
}

impl GlobalValue for OrdinalConditionalTransferEntropy {
    fn global_value(&self) -> f64 {
        self.inner.global_value()
    }
}

impl LocalValues for OrdinalConditionalTransferEntropy {
    fn local_values(&self) -> Array1<f64> {
        self.inner.local_values()
    }
}

impl OptionalLocalValues for OrdinalConditionalTransferEntropy {
    fn supports_local(&self) -> bool {
        self.inner.supports_local()
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        self.inner.local_values_opt()
    }
}

impl ConditionalTransferEntropyEstimator for OrdinalConditionalTransferEntropy {}
