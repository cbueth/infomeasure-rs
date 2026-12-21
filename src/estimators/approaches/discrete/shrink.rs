use crate::estimators::doc_macros::doc_snippets;
// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::estimators::approaches::discrete::counts::DiscreteCounts;
use crate::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use crate::estimators::approaches::discrete::discrete_utils::{DiscreteDataset, rows_as_vec};
use crate::estimators::traits::{
    GlobalValue, JointEntropy, LocalValues, OptionalLocalValues, ProbabilityMass,
};
use ndarray::{Array1, Array2};
use std::collections::HashMap;

/// Shrinkage (James–Stein) entropy estimator for discrete data (natural log base).
///
/// ## Theory
///
/// The Shrinkage estimator [Hausser & Strimmer, 2009](crate::guide::references#hausser2009) regularizes the empirical probability
/// distribution toward a uniform target using a data-driven shrinkage intensity $\lambda \in \[0,1\]$:
///
/// $$\hat{p}_i^{SHR} = \lambda t_i + (1-\lambda) \hat{p}_i^{ML}$$
///
/// where:
/// - $t_i = 1/K$ is the uniform distribution target.
/// - $\hat{p}_i^{\mathrm{ML}}$ is the Maximum Likelihood estimate.
/// - $\lambda$ is the shrinkage intensity, calculated to minimize the mean squared error.
///
/// This approach effectively reduces both variance and bias, particularly in undersampled
/// regimes where many bins have zero or low counts.
///
#[doc = doc_snippets!(discrete_guide_ref)]
pub struct ShrinkEntropy {
    dataset: DiscreteDataset,
}

impl crate::estimators::approaches::discrete::ResampleData for ShrinkEntropy {
    fn raw_data(&self) -> &Array1<i32> {
        &self.dataset.data
    }
    fn with_data(&self, data: Array1<i32>) -> Self {
        Self::new(data)
    }
}

impl ShrinkEntropy {
    pub fn new(data: Array1<i32>) -> Self {
        let dataset = DiscreteDataset::from_data(data);
        Self { dataset }
    }

    /// Borrowed, global-value-only variant of [`ShrinkEntropy::new`] that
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

    /// Build a vector of ShrinkEntropy estimators, one per row of a 2D array.
    pub fn from_rows(data: Array2<i32>) -> Vec<Self> {
        rows_as_vec(data).into_iter().map(Self::new).collect()
    }

    fn shrink_probs(&self) -> HashMap<i32, f64> {
        let n = self.dataset.n as f64;
        let k = self.dataset.k as f64;
        let t = 1.0 / k; // uniform target

        // MLE probabilities per symbol
        // u(x) = count/N
        // Precompute var(u) and msp
        let mut var_sum = 0.0_f64;
        let mut msp = 0.0_f64;
        for (&_val, &cnt) in self.dataset.counts.iter() {
            let u = (cnt as f64) / n;
            // variance term
            if self.dataset.n > 1 {
                var_sum += u * (1.0 - u) / (n - 1.0);
            }
            // mean squared difference to target
            msp += (u - t) * (u - t);
        }

        // lambda in [0,1]
        let lambda = if self.dataset.n <= 1 || msp == 0.0 {
            1.0
        } else {
            let l = var_sum / msp;
            l.clamp(0.0, 1.0)
        };

        let mut dist_shrink = HashMap::with_capacity(self.dataset.k);
        for (&val, &cnt) in self.dataset.counts.iter() {
            let u = (cnt as f64) / n;
            let p = lambda * t + (1.0 - lambda) * u;
            dist_shrink.insert(val, p);
        }
        dist_shrink
    }
}

impl ProbabilityMass for ShrinkEntropy {
    type Key = i32;

    /// James–Stein shrunk probabilities $\lambda t + (1-\lambda)\hat{p}^{ML}$.
    fn pmf(&self) -> rustc_hash::FxHashMap<i32, f64> {
        self.shrink_probs().into_iter().collect()
    }
}

impl GlobalValue for ShrinkEntropy {
    fn global_value(&self) -> f64 {
        // H = -sum p_shrink ln p_shrink over unique support
        let dist_shrink = self.shrink_probs();
        let mut h = 0.0_f64;
        for &p in dist_shrink.values() {
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
        h
    }
}

impl LocalValues for ShrinkEntropy {
    fn local_values(&self) -> Array1<f64> {
        self.dataset.require_local_data("Shrink");
        let dist_shrink = self.shrink_probs();
        // Local = -ln p_shrink(x)
        self.dataset.data.mapv(|v| -dist_shrink[&v].ln())
    }
}

impl JointEntropy for ShrinkEntropy {
    type Source = Array1<i32>;
    type Params = ();

    fn joint_entropy(series: &[Self::Source], _params: Self::Params) -> f64 {
        if series.is_empty() {
            return 0.0;
        }
        let joint_codes = reduce_joint_space_compact(series);
        let disc = ShrinkEntropy::new(joint_codes);
        GlobalValue::global_value(&disc)
    }
}

impl OptionalLocalValues for ShrinkEntropy {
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
