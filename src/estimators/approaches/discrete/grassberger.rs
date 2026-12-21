use crate::estimators::doc_macros::doc_snippets;
// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::estimators::approaches::discrete::counts::DiscreteCounts;
use crate::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use crate::estimators::approaches::discrete::discrete_utils::{DiscreteDataset, rows_as_vec};
use crate::estimators::traits::{GlobalValue, JointEntropy, LocalValues, OptionalLocalValues};
use ndarray::{Array1, Array2};
use statrs::function::gamma::digamma;

/// Grassberger ([1988](crate::guide::references#grassberger1988)) entropy estimator for discrete data.
///
/// ## Theory
///
/// The Grassberger estimator [Grassberger, 1988](crate::guide::references#grassberger1988) reduces small-sample bias
/// by replacing the $\log$ term in the Shannon formula with an expectation based on
/// the digamma function $\psi$ and an alternating term:
///
/// $$\hat{H}_{G} = \frac{1}{N} \sum n_i [\psi(N) - \psi(n_i) - (-1)^{n_i}/(n_i+1)]$$
///
/// where $n_i$ are the counts for each bin. This estimator is particularly effective
/// when some bins have very small counts (including $n_i=1$).
///
#[doc = doc_snippets!(discrete_guide_ref)]
pub struct GrassbergerEntropy {
    dataset: DiscreteDataset,
}

impl crate::estimators::approaches::discrete::ResampleData for GrassbergerEntropy {
    fn raw_data(&self) -> &Array1<i32> {
        &self.dataset.data
    }
    fn with_data(&self, data: Array1<i32>) -> Self {
        Self::new(data)
    }
}

impl GrassbergerEntropy {
    pub fn new(data: Array1<i32>) -> Self {
        let dataset = DiscreteDataset::from_data(data);
        Self { dataset }
    }

    /// Borrowed, global-value-only variant of [`GrassbergerEntropy::new`] that
    /// avoids an N-copy of the observations. Local values are unavailable on
    /// the result.
    pub fn from_slice(data: &[i32]) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed_histogram_without_dist(data),
        }
    }

    /// Borrowed, global-value-only variant with a known alphabet (`0..alphabet`);
    /// falls back to the general borrowed histogram if a code is out of range.
    /// Local values are unavailable on the result.
    pub fn from_slice_with_alphabet(data: &[i32], alphabet: usize) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed_histogram_with_alphabet_without_dist(
                data, alphabet,
            ),
        }
    }

    /// Global-value-only construction from validated support labels and counts.
    /// Local values are unavailable on the result.
    pub fn from_counts(counts: &DiscreteCounts) -> Self {
        Self {
            dataset: DiscreteDataset::from_labeled_counts_without_dist(
                counts.labels(),
                counts.counts(),
                counts.total(),
            ),
        }
    }

    /// Build a vector of GrassbergerEntropy estimators, one per row of a 2D array.
    pub fn from_rows(data: Array2<i32>) -> Vec<Self> {
        rows_as_vec(data).into_iter().map(Self::new).collect()
    }
}

impl GlobalValue for GrassbergerEntropy {
    fn global_value(&self) -> f64 {
        let n_total_ln = (self.dataset.n as f64).ln();
        let mut h = 0.0_f64;
        let n_f = self.dataset.n as f64;
        for &cnt in self.dataset.counts.values() {
            let n_i = cnt as i64;
            let n_if = cnt as f64;
            let sign = if n_i % 2 == 0 { 1.0 } else { -1.0 };
            let p_i = n_if / n_f;
            h += p_i * (n_total_ln - digamma(n_if) - sign / (n_if + 1.0));
        }
        h
    }
}

impl LocalValues for GrassbergerEntropy {
    fn local_values(&self) -> Array1<f64> {
        self.dataset.require_local_data("Grassberger");
        let n_total_ln = (self.dataset.n as f64).ln();
        self.dataset.data.mapv(|v| {
            let n_i = self.dataset.counts[&v] as i64; // integer count for (-1)^n
            let n_if = n_i as f64;
            let sign = if n_i % 2 == 0 { 1.0 } else { -1.0 };
            n_total_ln - digamma(n_if) - sign / (n_if + 1.0)
        })
    }
}

impl JointEntropy for GrassbergerEntropy {
    type Source = Array1<i32>;
    type Params = ();

    fn joint_entropy(series: &[Self::Source], _params: Self::Params) -> f64 {
        if series.is_empty() {
            return 0.0;
        }
        let joint_codes = reduce_joint_space_compact(series);
        let disc = GrassbergerEntropy::new(joint_codes);
        disc.global_value()
    }
}

impl OptionalLocalValues for GrassbergerEntropy {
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
