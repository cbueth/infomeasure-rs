use crate::estimators::doc_macros::doc_snippets;
// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::estimators::approaches::discrete::counts::DiscreteCounts;
use crate::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use crate::estimators::approaches::discrete::discrete_utils::{DiscreteDataset, rows_as_vec};
use crate::estimators::traits::{GlobalValue, JointEntropy, LocalValues, OptionalLocalValues};
use ndarray::{Array1, Array2};

/// Zhang entropy estimator for discrete data ([Lozano et al., 2017](crate::guide::references#lozano2017), fast formulation).
///
/// Implements an efficient series expansion that corrects the MLE bias by summing
/// a per-count term $t_2(n_i)$ over the support; supports local values which map each
/// sample to its symbol's contribution.
///
/// Cross-entropy is not implemented for Zhang estimator due to
/// theoretical inconsistencies in applying bias corrections from
/// different distributions.
///
/// Joint entropy is supported by reducing the joint space of multiple variables to a single
/// discrete representation before estimation.
///
#[doc = doc_snippets!(discrete_guide_ref)]
pub struct ZhangEntropy {
    dataset: DiscreteDataset,
}
impl crate::estimators::approaches::discrete::ResampleData for ZhangEntropy {
    fn raw_data(&self) -> &Array1<i32> {
        &self.dataset.data
    }
    fn with_data(&self, data: Array1<i32>) -> Self {
        Self::new(data)
    }
}

impl ZhangEntropy {
    pub fn new(data: Array1<i32>) -> Self {
        let dataset = DiscreteDataset::from_data(data);
        Self { dataset }
    }

    /// Borrowed, global-value-only variant of [`ZhangEntropy::new`] that avoids
    /// an N-copy of the observations. Local values are unavailable on the
    /// result.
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

    /// Build a vector of ZhangEntropy estimators, one per row of a 2D array.
    pub fn from_rows(data: Array2<i32>) -> Vec<Self> {
        rows_as_vec(data).into_iter().map(Self::new).collect()
    }

    /// Compute the bias correction term t2(n) for a given count.
    ///
    /// # Arguments
    ///
    /// * `n` - The observed count for a particular symbol
    /// * `total_samples` - The total number of samples (N) in the dataset
    ///
    /// # Returns
    ///
    /// The bias correction term t2(n) which accounts for finite-sample effects.
    /// Returns 0.0 if n is 0 or $n \leq N$ (boundary cases with no correction needed).
    #[inline]
    fn t2_for_count(n: usize, total_samples: usize) -> f64 {
        if n == 0 || n >= total_samples {
            return 0.0;
        }
        // Following Python implementation exactly:
        // factors = 1.0 - (valid_counts[:, None] - 1.0) / (N - k_values[None, :])
        // t1_matrix = factors.cumprod(axis=1)
        // t2_values = np_sum(t1_masked * reciprocal_k, axis=1)
        let nf = n as f64;
        let n_total = total_samples as f64;
        let mut h_hat = 0.0_f64;
        let mut t1 = 1.0_f64;
        for k in 1..=(total_samples - n) {
            let kf = k as f64;
            let factor = 1.0 - (nf - 1.0) / (n_total - kf);
            t1 *= factor;
            h_hat += t1 / kf;
        }
        h_hat
    }
}

impl GlobalValue for ZhangEntropy {
    fn global_value(&self) -> f64 {
        let n = self.dataset.n;
        let mut h = 0.0_f64;
        let nf = n as f64;
        for &cnt in self.dataset.counts.values() {
            h += (cnt as f64 / nf) * Self::t2_for_count(cnt, n);
        }
        h
    }
}

impl LocalValues for ZhangEntropy {
    fn local_values(&self) -> Array1<f64> {
        self.dataset.require_local_data("Zhang");
        // Precompute contribution per unique symbol
        use std::collections::HashMap;
        let mut contrib: HashMap<i32, f64> = HashMap::with_capacity(self.dataset.k);
        let n = self.dataset.n;
        for (&val, &cnt) in self.dataset.counts.iter() {
            let t2 = Self::t2_for_count(cnt, n);
            // In Zhang estimator, local values are defined as the inner summation t2(n_i)
            // such that global_H = sum( p_i * t2(n_i) ) = mean( t2(n_sampled) )
            contrib.insert(val, t2);
        }
        self.dataset.data.mapv(|v| contrib[&v])
    }
}

impl JointEntropy for ZhangEntropy {
    type Source = Array1<i32>;
    type Params = ();

    fn joint_entropy(series: &[Self::Source], _params: Self::Params) -> f64 {
        if series.is_empty() {
            return 0.0;
        }
        let joint_codes = reduce_joint_space_compact(series);
        let disc = ZhangEntropy::new(joint_codes);
        GlobalValue::global_value(&disc)
    }
}

impl OptionalLocalValues for ZhangEntropy {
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
