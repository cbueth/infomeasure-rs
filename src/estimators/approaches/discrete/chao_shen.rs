use crate::estimators::doc_macros::doc_snippets;
// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2};

use crate::estimators::approaches::discrete::counts::DiscreteCounts;
use crate::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use crate::estimators::approaches::discrete::discrete_utils::{DiscreteDataset, rows_as_vec};
use crate::estimators::traits::{GlobalValue, JointEntropy, OptionalLocalValues};

/// Chao–Shen coverage-adjusted entropy estimator for discrete data (natural log base).
///
/// ## Theory
///
/// The Chao-Shen estimator [Chao & Shen, 2003](crate::guide::references#chao2003) accounts for unobserved states by
/// combining the Horvitz-Thompson adjustment with a sample coverage estimate $C$:
///
/// $$\hat{H}_{CS} = - \sum_{i=1}^{K} \frac{C \hat{p}_i^{ML} \log (C \hat{p}_i^{ML})}{1 - (1 - C \hat{p}_i^{ML})^N}$$
///
/// where:
/// - $C = 1 - f_1/N$ is the Good-Turing estimate of sample coverage.
/// - $f_1$ is the number of singletons (bins with count 1).
/// - $\hat{p}_i^{\mathrm{ML}}$ is the Maximum Likelihood estimate.
/// - $N$ is the total number of samples.
///
/// This estimator is particularly useful for highly diverse populations where many states
/// remain unobserved in the sample.
///
#[doc = doc_snippets!(discrete_guide_ref)]
pub struct ChaoShenEntropy {
    dataset: DiscreteDataset,
}

impl crate::estimators::approaches::discrete::ResampleData for ChaoShenEntropy {
    fn raw_data(&self) -> &Array1<i32> {
        &self.dataset.data
    }
    fn with_data(&self, data: Array1<i32>) -> Self {
        Self::new(data)
    }
}

impl ChaoShenEntropy {
    pub fn new(data: Array1<i32>) -> Self {
        let dataset = DiscreteDataset::from_data(data);
        Self { dataset }
    }

    /// Borrowed, global-value-only variant of [`ChaoShenEntropy::new`] that
    /// avoids an N-copy of the observations.
    pub fn from_slice(data: &[i32]) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed_histogram(data),
        }
    }

    /// Borrowed, global-value-only variant with a known alphabet (`0..alphabet`);
    /// falls back to the general borrowed histogram if a code is out of range.
    pub fn from_slice_with_alphabet(data: &[i32], alphabet: usize) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed_histogram_with_alphabet(data, alphabet),
        }
    }

    /// Global-value-only construction from validated support labels and counts.
    pub fn from_counts(counts: &DiscreteCounts) -> Self {
        Self {
            dataset: DiscreteDataset::from_labeled_counts(
                counts.labels(),
                counts.counts(),
                counts.total(),
            ),
        }
    }

    /// Build a vector of ChaoShenEntropy estimators, one per row of a 2D array.
    pub fn from_rows(data: Array2<i32>) -> Vec<Self> {
        rows_as_vec(data).into_iter().map(Self::new).collect()
    }
}

impl GlobalValue for ChaoShenEntropy {
    fn global_value(&self) -> f64 {
        let n = self.dataset.n as f64;
        if n == 0.0 {
            return 0.0;
        }

        // Number of singletons f1
        let mut f1: usize = 0;
        for &cnt in self.dataset.counts.values() {
            if cnt == 1 {
                f1 += 1;
            }
        }
        if (f1 as f64) == n {
            // avoid C=0
            f1 = f1.saturating_sub(1);
        }

        let c_cov = 1.0 - (f1 as f64) / n; // coverage C

        // Sum over bins: - sum( pa * ln(pa) / la ) where pa = C * p_ml, la = 1 - (1 - pa)^N
        let mut h = 0.0_f64;
        for (&_val, &p_ml) in &self.dataset.dist {
            let pa = c_cov * p_ml;
            if pa <= 0.0 {
                continue;
            }
            let la = 1.0 - (1.0 - pa).powf(n);
            if la <= 0.0 {
                continue;
            }
            h -= pa * pa.ln() / la;
        }
        h
    }
}

impl OptionalLocalValues for ChaoShenEntropy {
    fn supports_local(&self) -> bool {
        false
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        Err(
            "Local values are not supported for Chao-Shen estimator as it's only defined for global entropy.",
        )
    }
}

impl JointEntropy for ChaoShenEntropy {
    type Source = Array1<i32>;
    type Params = ();

    fn joint_entropy(series: &[Self::Source], _params: Self::Params) -> f64 {
        if series.is_empty() {
            return 0.0;
        }
        let joint_codes = reduce_joint_space_compact(series);
        let disc = ChaoShenEntropy::new(joint_codes);
        GlobalValue::global_value(&disc)
    }
}
