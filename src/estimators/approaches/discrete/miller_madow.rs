use crate::estimators::doc_macros::doc_snippets;
// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::estimators::approaches::discrete::counts::DiscreteCounts;
use crate::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use crate::estimators::approaches::discrete::discrete_utils::{DiscreteDataset, rows_as_vec};
use crate::estimators::traits::{
    CrossEntropy, GlobalValue, JointEntropy, LocalValues, OptionalLocalValues,
};
use ndarray::{Array1, Array2};

/// Miller–Madow entropy estimator for discrete data (natural log base).
///
/// ## Theory
///
/// The Miller-Madow estimator corrects the Maximum Likelihood
/// Estimator (MLE) by adding a term related to the number of bins $K$:
///
/// $$\hat{H}_{\mathrm{MM}} = \hat{H}_{\mathrm{MLE}} + \frac{K-1}{2N}$$
///
/// where:
/// - $\hat{H}_{\mathrm{MLE}}$ is the Maximum Likelihood estimate.
/// - $K$ is the number of bins with non-zero counts.
/// - $N$ is the total number of samples.
///
/// This correction is based on a second-order Taylor expansion of the entropy function
/// and is most effective when $N \gg K$.
///
#[doc = doc_snippets!(discrete_guide_ref)]
pub struct MillerMadowEntropy {
    dataset: DiscreteDataset,
}

impl crate::estimators::approaches::discrete::ResampleData for MillerMadowEntropy {
    fn raw_data(&self) -> &Array1<i32> {
        &self.dataset.data
    }
    fn with_data(&self, data: Array1<i32>) -> Self {
        Self::new(data)
    }
}

impl MillerMadowEntropy {
    pub fn new(data: Array1<i32>) -> Self {
        let dataset = DiscreteDataset::from_data(data);
        Self { dataset }
    }

    /// Borrowed, global-value-only variant of [`MillerMadowEntropy::new`] that
    /// avoids an N-copy of the observations. Local values are unavailable on
    /// the result.
    pub fn from_slice(data: &[i32]) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed_histogram(data),
        }
    }

    /// Borrowed, global-value-only variant with a known alphabet (`0..alphabet`);
    /// falls back to the general borrowed histogram if a code is out of range.
    /// Local values are unavailable on the result.
    pub fn from_slice_with_alphabet(data: &[i32], alphabet: usize) -> Self {
        Self {
            dataset: DiscreteDataset::from_borrowed_histogram_with_alphabet(data, alphabet),
        }
    }

    /// Global-value-only construction from validated support labels and counts.
    /// Local values are unavailable on the result; cross-entropy is supported.
    pub fn from_counts(counts: &DiscreteCounts) -> Self {
        Self {
            dataset: DiscreteDataset::from_labeled_counts(
                counts.labels(),
                counts.counts(),
                counts.total(),
            ),
        }
    }

    /// Build a vector of MillerMadowEntropy estimators, one per row of a 2D array.
    pub fn from_rows(data: Array2<i32>) -> Vec<Self> {
        rows_as_vec(data).into_iter().map(Self::new).collect()
    }

    #[inline]
    fn correction(&self) -> f64 {
        // (K - 1) / (2N)
        (self.dataset.k.saturating_sub(1) as f64) / (2.0 * self.dataset.n as f64)
    }
}

impl GlobalValue for MillerMadowEntropy {
    fn global_value(&self) -> f64 {
        // H_MM = H_MLE + (K-1)/(2N)
        let n_f = self.dataset.n as f64;
        let mut h = 0.0_f64;
        for &cnt in self.dataset.counts.values() {
            let p = (cnt as f64) / n_f;
            h -= if p > 0.0 { p * p.ln() } else { 0.0 };
        }
        h + self.correction()
    }
}

impl LocalValues for MillerMadowEntropy {
    /// # Panics
    ///
    /// Panics if built from a borrowed slice or precomputed counts.
    fn local_values(&self) -> Array1<f64> {
        self.dataset.require_local_data("Miller-Madow");
        let corr = self.correction();
        // Local MLE values $= -\ln p(x)$; add global MM correction uniformly
        let p_local = self.dataset.map_probs();
        -p_local.mapv(f64::ln) + corr
    }
}

impl CrossEntropy for MillerMadowEntropy {
    /// Cross-entropy $H_{\mathrm{MM}}(P, Q) = -\sum_x p(x) \ln q(x) +$ correction
    /// where correction $= (((K_p + K_q)/2) - 1) / (N_p + N_q)$
    fn cross_entropy(&self, other: &MillerMadowEntropy) -> f64 {
        use std::collections::HashSet;
        // Build sets of supports
        let supp_p: HashSet<i32> = self.dataset.counts.keys().cloned().collect();
        let supp_q: HashSet<i32> = other.dataset.counts.keys().cloned().collect();
        let inter: HashSet<i32> = supp_p.intersection(&supp_q).cloned().collect();
        if inter.is_empty() {
            return 0.0;
        }
        // Probability maps (ML)
        let p_map = &self.dataset.dist; // value -> p
        let q_map = &other.dataset.dist; // value -> q
        let mut h = 0.0_f64;
        for v in inter {
            if let (Some(&p), Some(&q)) = (p_map.get(&v), q_map.get(&v))
                && p > 0.0
                && q > 0.0
            {
                h -= p * q.ln();
            }
        }
        let n_total = (self.dataset.n + other.dataset.n) as f64;
        let k_avg_minus1 = ((self.dataset.k + other.dataset.k) as f64) / 2.0 - 1.0;
        h + (k_avg_minus1 / n_total)
    }
}

impl JointEntropy for MillerMadowEntropy {
    type Source = Array1<i32>;
    type Params = ();

    fn joint_entropy(series: &[Self::Source], _params: Self::Params) -> f64 {
        if series.is_empty() {
            return 0.0;
        }
        let joint_codes = reduce_joint_space_compact(series);
        let disc = MillerMadowEntropy::new(joint_codes);
        GlobalValue::global_value(&disc)
    }
}

impl OptionalLocalValues for MillerMadowEntropy {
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
