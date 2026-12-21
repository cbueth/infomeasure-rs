use crate::estimators::doc_macros::doc_snippets;
// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2};

use crate::estimators::approaches::discrete::counts::DiscreteCounts;
use crate::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use crate::estimators::approaches::discrete::discrete_utils::{DiscreteDataset, rows_as_vec};
use crate::estimators::traits::{GlobalValue, JointEntropy, LocalValues, OptionalLocalValues};

/// Bonachela entropy estimator for discrete data (natural log base).
///
/// ## Theory
///
/// The Bonachela estimator [Bonachela et al., 2008](crate::guide::references#bonachela2008) is designed for very small sample
/// sizes. It provides a bias correction based on a harmonic sum:
///
/// $$\hat{H}_{B} = \frac{1}{N+2} \sum_{i=1}^{K} \left( (n_i + 1) \sum_{j=n_i + 2}^{N+2} \frac{1}{j} \right)$$
///
/// where $n_i$ are the counts for each bin and $N$ is the total number of samples.
/// This estimator is particularly robust when the number of observed samples is comparable
/// to the number of bins.
///
#[doc = doc_snippets!(discrete_guide_ref)]
pub struct BonachelaEntropy {
    dataset: DiscreteDataset,
}

impl crate::estimators::approaches::discrete::ResampleData for BonachelaEntropy {
    fn raw_data(&self) -> &Array1<i32> {
        &self.dataset.data
    }
    fn with_data(&self, data: Array1<i32>) -> Self {
        Self::new(data)
    }
}

impl BonachelaEntropy {
    pub fn new(data: Array1<i32>) -> Self {
        let dataset = DiscreteDataset::from_data(data);
        Self { dataset }
    }

    /// Borrowed, global-value-only variant of [`BonachelaEntropy::new`] that
    /// avoids an N-copy of the observations.
    pub fn from_slice(data: &[i32]) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed_histogram_without_dist(data),
        }
    }

    /// Borrowed, global-value-only variant with a known alphabet (`0..alphabet`);
    /// falls back to the general borrowed histogram if a code is out of range.
    pub fn from_slice_with_alphabet(data: &[i32], alphabet: usize) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed_histogram_with_alphabet_without_dist(
                data, alphabet,
            ),
        }
    }

    /// Global-value-only construction from validated support labels and counts.
    pub fn from_counts(counts: &DiscreteCounts) -> Self {
        Self {
            dataset: DiscreteDataset::from_labeled_counts_without_dist(
                counts.labels(),
                counts.counts(),
                counts.total(),
            ),
        }
    }

    /// Build a vector of BonachelaEntropy estimators, one per row of a 2D array.
    pub fn from_rows(data: Array2<i32>) -> Vec<Self> {
        rows_as_vec(data).into_iter().map(Self::new).collect()
    }
}

impl GlobalValue for BonachelaEntropy {
    fn global_value(&self) -> f64 {
        let n = self.dataset.n;
        if n == 0 {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        // For each count n_i, compute (n_i + 1) * sum_{j=n_i+2}^{N+2} 1/j
        for &cnt in self.dataset.counts.values() {
            let ni_plus1 = (cnt + 1) as f64;
            let start_j = cnt + 2;
            let end_j = n + 2;
            if start_j <= end_j {
                let mut inner = 0.0_f64;
                for j in start_j..=end_j {
                    inner += 1.0 / (j as f64);
                }
                acc += ni_plus1 * inner;
            }
        }
        acc / ((n + 2) as f64)
    }
}

impl LocalValues for BonachelaEntropy {
    fn local_values(&self) -> Array1<f64> {
        self.dataset.require_local_data("Bonachela");
        Array1::zeros(0)
    }
}

impl JointEntropy for BonachelaEntropy {
    type Source = Array1<i32>;
    type Params = ();

    fn joint_entropy(series: &[Self::Source], _params: Self::Params) -> f64 {
        if series.is_empty() {
            return 0.0;
        }
        let joint_codes = reduce_joint_space_compact(series);
        let disc = BonachelaEntropy::new(joint_codes);
        disc.global_value()
    }
}

impl OptionalLocalValues for BonachelaEntropy {
    fn supports_local(&self) -> bool {
        false
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        Err(
            "Local values are not supported for Bonachela estimator as it's only defined for global entropy.",
        )
    }
}
