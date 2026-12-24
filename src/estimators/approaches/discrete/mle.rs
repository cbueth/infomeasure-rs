use crate::estimators::doc_macros::doc_snippets;
// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::estimators::approaches::discrete::counts::DiscreteCounts;
use crate::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use crate::estimators::approaches::discrete::discrete_utils::{DiscreteDataset, rows_as_vec};
use crate::estimators::traits::{
    CrossEntropy, GlobalValue, JointEntropy, LocalValues, OptionalLocalValues, ProbabilityMass,
};
use ndarray::{Array1, Array2};

/// Standard Shannon entropy estimator for discrete data using maximum likelihood (natural log base).
///
/// ## Theory
///
/// The Maximum Likelihood Estimator (MLE), also known as the plug-in estimator, computes
/// entropy directly from empirical frequencies:
///
/// $$\hat{H}_{MLE} = -\sum_{i=1}^{K} \hat{p}_i \log \hat{p}_i, \quad \hat{p}_i = \frac{n_i}{N}$$
///
/// where:
/// - $n_i$ are counts of unique values.
/// - $N$ is the total number of samples.
/// - $K$ is the number of unique bins.
///
/// While simple and fast, MLE is known to be negatively biased for small sample sizes.
///
#[doc = doc_snippets!(discrete_guide_ref)]
pub struct DiscreteEntropy {
    pub(crate) dataset: DiscreteDataset,
}

impl crate::estimators::approaches::discrete::ResampleData for DiscreteEntropy {
    fn raw_data(&self) -> &Array1<i32> {
        &self.dataset.data
    }
    fn with_data(&self, data: Array1<i32>) -> Self {
        Self::new(data)
    }
}

impl DiscreteEntropy {
    pub fn new(data: Array1<i32>) -> Self {
        let dataset = DiscreteDataset::from_data(data);
        Self { dataset }
    }

    /// Global-value-only variant of [`DiscreteEntropy::new`] that borrows the
    /// observations instead of taking ownership, avoiding an N-copy per call.
    /// Local values are unavailable on the result.
    pub fn from_slice(data: &[i32]) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed(data),
        }
    }

    /// Borrowed, global-value-only variant with a **known alphabet** (`0..alphabet`):
    /// counts into a dense histogram in a single pass and computes the entropy
    /// eagerly — the fast path the discrete benchmarks use.
    pub fn from_slice_with_alphabet(data: &[i32], alphabet: usize) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed_with_alphabet(data, alphabet),
        }
    }

    /// Global-value-only construction from validated support labels and counts.
    ///
    /// Avoids owning or recounting raw observations. Local values are
    /// unavailable on the result; cross-entropy is still supported:
    ///
    /// ```rust
    /// use infomeasure::estimators::approaches::discrete::DiscreteCounts;
    /// use infomeasure::estimators::approaches::discrete::mle::DiscreteEntropy;
    /// use infomeasure::estimators::traits::CrossEntropy;
    ///
    /// let p = DiscreteCounts::try_new(&[0, 1], &[3, 1]).unwrap();
    /// let q = DiscreteCounts::try_new(&[0, 1], &[1, 3]).unwrap();
    /// let ce = DiscreteEntropy::from_counts(&p).cross_entropy(&DiscreteEntropy::from_counts(&q));
    /// assert!(ce > 0.0);
    /// ```
    pub fn from_counts(counts: &DiscreteCounts) -> Self {
        Self {
            dataset: DiscreteDataset::from_labeled_counts(
                counts.labels(),
                counts.counts(),
                counts.total(),
            ),
        }
    }

    /// Build a vector of DiscreteEntropy estimators, one per row of a 2D array.
    pub fn from_rows(data: Array2<i32>) -> Vec<Self> {
        #[cfg(feature = "gpu")]
        {
            if let Some(counts_per_row) =
                crate::estimators::approaches::discrete::mle_gpu::gpu_histogram_rows_dense(&data)
            {
                // Build using precomputed counts to avoid CPU histogram work
                let rows = rows_as_vec(data.clone());
                return rows
                    .into_iter()
                    .zip(counts_per_row)
                    .map(|(row, counts)| {
                        let dataset = DiscreteDataset::from_counts_and_data(row, counts);
                        Self { dataset }
                    })
                    .collect();
            }
        }
        // Fallback to CPU path
        rows_as_vec(data).into_iter().map(Self::new).collect()
    }
}

impl GlobalValue for DiscreteEntropy {
    /// Calculate global entropy for the data set.
    fn global_value(&self) -> f64 {
        // The borrowed constructor precomputes this via a dense histogram.
        if let Some(h) = self.dataset.entropy {
            return h;
        }
        let n_f = self.dataset.n as f64;
        // -sum(p * ln p). Order of iteration doesn't matter for sum.
        let mut h = 0.0_f64;
        for &cnt in self.dataset.counts.values() {
            let p = (cnt as f64) / n_f;
            h -= if p > 0.0 { p * p.ln() } else { 0.0 };
        }
        h
    }
}

impl LocalValues for DiscreteEntropy {
    /// Calculate local entropy values for each element in the dataset.
    ///
    /// # Panics
    ///
    /// Panics if built from a borrowed slice or precomputed counts (no
    /// per-sample sequence retained); check [`OptionalLocalValues::supports_local`].
    fn local_values(&self) -> Array1<f64> {
        self.dataset.require_local_data("MLE");
        // Map each value to its probability: local = -ln p(x)
        let p_local = self.dataset.map_probs();
        -p_local.mapv(f64::ln)
    }
}

impl CrossEntropy for DiscreteEntropy {
    /// Cross-entropy H(P||Q) = -Σ_x p(x) ln q(x)
    fn cross_entropy(&self, other: &DiscreteEntropy) -> f64 {
        use std::collections::HashSet;
        // Probability look-ups (materialised for the borrowed/dense constructor).
        let p_map = self.dataset.prob_map();
        let q_map = other.dataset.prob_map();
        let supp_p: HashSet<i32> = p_map.keys().cloned().collect();
        let supp_q: HashSet<i32> = q_map.keys().cloned().collect();
        let inter: HashSet<i32> = supp_p.intersection(&supp_q).cloned().collect();
        if inter.is_empty() {
            return 0.0;
        }

        let mut h = 0.0_f64;
        for v in inter {
            if let (Some(&p), Some(&q)) = (p_map.get(&v), q_map.get(&v))
                && p > 0.0
                && q > 0.0
            {
                h -= p * q.ln();
            }
        }
        h
    }
}

impl ProbabilityMass for DiscreteEntropy {
    type Key = i32;

    /// Empirical probabilities $\hat{p}(x) = n_x / N$ over the observed support.
    fn pmf(&self) -> rustc_hash::FxHashMap<i32, f64> {
        self.dataset.prob_map()
    }
}

impl JointEntropy for DiscreteEntropy {
    type Source = Array1<i32>;
    type Params = ();

    fn joint_entropy(series: &[Self::Source], _params: Self::Params) -> f64 {
        if series.is_empty() {
            return 0.0;
        }
        let joint_codes = reduce_joint_space_compact(series);
        let disc = DiscreteEntropy::new(joint_codes);
        GlobalValue::global_value(&disc)
    }
}

impl OptionalLocalValues for DiscreteEntropy {
    fn supports_local(&self) -> bool {
        self.dataset.has_data
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        if !self.dataset.has_data {
            return Err(
                "local values need owned data; built from a borrowed slice or precomputed counts",
            );
        }
        Ok(self.local_values())
    }
}
