// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Discrete Entropy Estimators
//!
//! This page documents the discrete entropy estimators available in the crate.
//!
//! ## Available Estimators
//!
//! ### Maximum Likelihood (MLE)
//! The standard plug-in estimator:
//! $$\hat{H}_{\mathrm{MLE}} = -\sum \hat{p}_i \log \hat{p}_i$$
//! Fast but negatively biased for small samples.
//!
//! ### Miller-Madow
//! Corrects MLE by adding a term related to the number of bins $K$:
//! $$\hat{H}_{\mathrm{MM}} = \hat{H}_{\mathrm{MLE}} + \frac{K-1}{2N}$$
//!
//! ### Shrinkage (James-Stein)
//! Regularizes probabilities toward uniform distribution ($1/K$):
//! $$\hat{p}_i^{\mathrm{SHR}} = \lambda (1/K) + (1-\lambda) \hat{p}_i^{\mathrm{ML}}$$
//!
//! ### Grassberger
//! Uses the property that the expectation of the digamma function $\psi$ is related to entropy:
//! $$\hat{H}_{\mathrm{G}} = \frac{1}{N} \sum n_i [\psi(N) - \psi(n_i)]$$
//!
//! ### Bonachela
//! Designed for very small samples:
//! $$\hat{H}_{\mathrm{B}} = \frac{1}{N+2} \sum_{i=1}^{K} \left( (n_i + 1) \sum_{j=n_i + 2}^{N+2} \frac{1}{j} \right)$$
//!
//! ### Chao-Shen
//! Accounts for unobserved states using Horvitz-Thompson adjustment and coverage $C$:
//! $$\hat{H}_{\mathrm{CS}} = - \sum \frac{C \hat{p}_i^{\mathrm{ML}} \log (C \hat{p}_i^{\mathrm{ML}})}{1 - (1 - C \hat{p}_i^{\mathrm{ML}})^N}$$
//!
//! ### NSB (Nemenman-Shafee-Bialek)
//! Bayesian estimator that averages over Dirichlet priors to provide a flat prior over entropy.
//! Particularly robust for extremely undersampled data.
//!
//! ## Summary Table
//!
//! | Estimator | Constructor | Bias Correction | Local Values |
//! |-----------|-------------|-----------------|--------------|
//! | MLE | [`Entropy::new_discrete`](crate::estimators::entropy::Entropy::new_discrete) | None | ✅ |
//! | Miller-Madow | [`Entropy::new_miller_madow`](crate::estimators::entropy::Entropy::new_miller_madow) | $(K-1)/(2N)$ | ❌ |
//! | Shrinkage | [`Entropy::new_shrink`](crate::estimators::entropy::Entropy::new_shrink) | James-Stein | ✅ |
//! | Grassberger | [`Entropy::new_grassberger`](crate::estimators::entropy::Entropy::new_grassberger) | Digamma-based | ✅ |
//! | Zhang | [`Entropy::new_zhang`](crate::estimators::entropy::Entropy::new_zhang) | Cumulative product | ❌ |
//! | Bayes | [`Entropy::new_bayes`](crate::estimators::entropy::Entropy::new_bayes) | Dirichlet prior | ❌ |
//! | Bonachela | [`Entropy::new_bonachela`](crate::estimators::entropy::Entropy::new_bonachela) | Harmonic sum | ❌ |
//! | Chao-Shen | [`Entropy::new_chao_shen`](crate::estimators::entropy::Entropy::new_chao_shen) | Coverage-based | ❌ |
//! | Chao-Wang-Jost | [`Entropy::new_chao_wang_jost`](crate::estimators::entropy::Entropy::new_chao_wang_jost) | Coverage-based | ❌ |
//! | NSB | [`Entropy::new_nsb`](crate::estimators::entropy::Entropy::new_nsb) | Bayesian mixture | ❌ |
//! | ANSB | [`Entropy::new_ansb`](crate::estimators::entropy::Entropy::new_ansb) | Asymptotic NSB | ❌ |
//!
//! ## Quick Start
//!
//! ```rust
//! use infomeasure::estimators::entropy::Entropy;
//! use infomeasure::estimators::traits::GlobalValue;
//! use ndarray::array;
//! use approx::assert_abs_diff_eq;
//!
//! let data = array![0, 1, 0, 1, 0, 1, 0, 1];
//!
//! // MLE (fastest): uniform binary has H = log(2) ≈ 0.693147 nats
//! let h_mle = Entropy::new_discrete(data.clone()).global_value();
//! assert_abs_diff_eq!(h_mle, 0.693147, epsilon = 1e-4);
//!
//! // Miller-Madow (simple bias correction): slightly higher than MLE
//! let h_mm = Entropy::new_miller_madow(data.clone()).global_value();
//! assert!(h_mm > h_mle);
//!
//! // Shrinkage (good for small samples): regularized estimate
//! let h_shrink = Entropy::new_shrink(data).global_value();
//! assert!(h_shrink >= 0.0);
//! ```
//!
//! ## When to Use Which?
//!
//! - **Large samples (N > 1000)**: MLE or Miller-Madow
//! - **Small samples**: Shrinkage, NSB, or Chao-Shen
//! - **Correlated data**: NSB
//! - **Undersampled**: Chao-Shen, Chao-Wang-Jost, ANSB
//!
//! ## Performance
//!
//! Entropy is a single histogram, so there is no alphabet cross-product to
//! scan: for the MLE average, prefer
//! [`new_discrete_from_slice`](crate::estimators::entropy::Entropy::new_discrete_from_slice),
//! which borrows the codes instead of taking an owned [`ndarray::Array1`]. The
//! known-alphabet/global-only builder applies to the joint measures (MI, CMI,
//! TE, CTE) — see
//! [Performance Benchmarks](crate::guide::benchmarks#dense-direct-paths-and-the-known-alphabet-builder).
//!
//! ## Borrowed, Known-Alphabet and Counts-Based Construction
//!
//! Every discrete entropy estimator has borrowed-slice constructors
//! (`from_slice` / `from_slice_with_alphabet` on the estimator type, and
//! `new_*_from_slice` / `new_*_from_slice_with_alphabet` on
//! [`Entropy`](crate::estimators::entropy::Entropy)) that
//! avoid copying the raw observation sequence. They preserve the estimator's
//! parameters (Bayes `alpha` / `k_override`, ANSB `k_override` / threshold,
//! NSB `k_override`).
//!
//! If the caller has already factorized labels and counted observations, build
//! a validated [`DiscreteCounts`](crate::estimators::approaches::discrete::DiscreteCounts)
//! once and pass it to `from_counts` / `new_*_from_counts`:
//!
//! ```rust
//! use infomeasure::estimators::approaches::discrete::DiscreteCounts;
//! use infomeasure::estimators::entropy::{Entropy, GlobalValue};
//! use infomeasure::estimators::traits::OptionalLocalValues;
//!
//! let counts = DiscreteCounts::try_new(&[-3, 7], &[3, 1]).unwrap();
//! let est = Entropy::new_discrete_from_counts(&counts);
//! assert!(!est.supports_local()); // no per-sample sequence retained
//! assert!(est.local_values_opt().is_err());
//! assert!(est.global_value() > 0.0);
//! ```
//!
//! Borrowed, known-alphabet and counts-based constructions are
//! **global-value-only**:
//! [`OptionalLocalValues::supports_local`](crate::estimators::traits::OptionalLocalValues::supports_local)
//! is `false` and
//! [`OptionalLocalValues::local_values_opt`](crate::estimators::traits::OptionalLocalValues::local_values_opt)
//! returns an error (owned
//! constructors keep their previous local-value behaviour). Global and local
//! requests do not mutate the estimator, so call order never changes which
//! results are available. See
//! [`OptionalLocalValues`](crate::estimators::traits::OptionalLocalValues).
//!
//! [`DiscreteCounts`]: crate::estimators::approaches::discrete::DiscreteCounts
//!
//! See the [Estimator Selection Guide](crate::guide::estimator_selection) for detailed recommendations.
//!
//! ## See Also
//!
//! - [Entropy Overview](super) — All entropy estimators
//! - [Mutual Information](super::super::mutual_information) — Uses entropy
//! - [Conditional Entropy](super::super::cond_entropy) — Uses joint entropy
