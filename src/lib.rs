// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/cbueth/infomeasure/refs/heads/main/docs/_static/im_icon_transparent-200x200.png"
)]

//! <div class="warning">
//!
//! **v0.8.0 — Now available!**
//!
//! All core features of the
//! [infomeasure Python package](https://github.com/cbueth/infomeasure)
//! have been reimplemented in Rust.
//! [Report issues or suggestions here](https://codeberg.org/cbueth/infomeasure-rs/issues).
//! Project home: <https://infomeasure.org/>.
//! Paper: [Entropy 28(12):1309](https://doi.org/10.3390/e28121309).
//!
//! See the [Rust vs Python section in the guide](crate::guide) for a detailed comparison.
//! And check out the [benchmark page](https://infomeasure.org/benchmarks/).
//!
//! </div>
//!
//! High-performance Rust library for information-theoretic measures including entropy,
//! mutual information, transfer entropy, and the Kullback–Leibler and Jensen–Shannon
//! divergences with multiple estimation approaches.
//!
//! # Quick Start
//!
//! ```rust
//! use infomeasure::estimators::entropy::Entropy;
//! use infomeasure::estimators::traits::GlobalValue;
//! use ndarray::array;
//!
//! // Discrete entropy
//! let data = array![1, 2, 1, 3, 2, 1];
//! let entropy = Entropy::new_discrete(data).global_value();
//!
//! // Kernel entropy for continuous data
//! let continuous = array![[1.0, 1.5], [2.0, 3.0], [4.0, 5.0]];
//! let kernel_entropy = Entropy::nd_kernel::<2>(continuous, 1.0).global_value();
//! ```
//!
//! # Features
//!
//! | Measure | Discrete | Kernel | Ordinal | Exp. Family | Notes |
//! |---------|----------|--------|---------|-------------|-------|
//! | Entropy | ✅ | ✅ | ✅ | ✅ | All variants |
//! | Joint Entropy | ✅ | ✅ | ✅ | ✅ | Via multi-variable estimators |
//! | Conditional Entropy | ✅ | ✅ | ✅ | ✅ | |
//! | Cross-Entropy | ✅[^1] | ✅ | ✅ | ✅ | All approaches |
//! | KLD | ✅ | ✅ | ✅ | ✅ | Via cross-entropy |
//! | JSD | ✅[^2] | ✅ | ✅ | ❌ | Via pmf mixture / pooled KDE |
//! | MI | ✅ | ✅ | ✅ | ✅ | All variants |
//! | CMI | ✅ | ✅ | ✅ | ✅ | Conditional MI |
//! | TE | ✅ | ✅ | ✅ | ✅ | Transfer Entropy |
//! | CTE | ✅ | ✅ | ✅ | ✅ | Conditional TE |
//!
//! ✅ = Implemented | ⚠️ = Available via trait | ❌ = Not implemented
//!
//! [^1]: For discrete estimators, cross-entropy is only available for MLE, Miller-Madow, and Bayesian estimators. NSB, Chao-Shen, and Chao-Wang-Jost do not support cross-entropy due to theoretical inconsistencies in applying bias corrections to cross-entropy.
//!
//! [^2]: JSD requires a mixture distribution: it is available for estimators exposing a normalized pmf (discrete MLE, Bayes, shrinkage, ordinal) and for kernel via pooling the samples. Differential/generalized-entropy estimators (Kozachenko-Leonenko, Rényi, Tsallis) are mathematically excluded.
//!
//! # Estimation Approaches
//!
//! ## Discrete Estimation
//! Histogram-based probability estimation for categorical or binned data.
//! Supports 11+ bias-corrected estimators (MLE, Miller-Madow, NSB, etc.).
//!
//! ## Kernel Estimation
//! Non-parametric density estimation for continuous data using Box and Gaussian kernels.
//! Optional `gpu` or `parallel` acceleration for large datasets.
//!
//! ## Ordinal Pattern Analysis
//! Permutation pattern encoding for time series data, robust to amplitude variations.
//!
//! ## Exponential Family (k-NN)
//! Distance-based estimation using k-nearest neighbours for differential entropy.
//! Supports Rényi and Tsallis generalized entropies, with an optional dense `gpu`
//! tier for high-dimensional, large-$N$ data.
//!
//! # Architecture
//!
//! The library follows a four-layer architecture:
//!
//! 1. **Public API Layer**: Factory types (`Entropy`, `MutualInformation`, `TransferEntropy`)
//! 2. **Estimation Approaches**: Four independent strategies for different data types
//! 3. **Core Infrastructure**: Shared traits and data structures
//! 4. **Performance Layer**: Optional GPU acceleration and mathematical optimisations
//!
//! # Feature Flags
//!
//! - `gpu`: Enable GPU acceleration (wgpu) for kernel estimators, the discrete
//!   histogram, and the dense k-NN tier of the exponential-family estimators.
//!   Preferred for dense, large-N work on machines with a hardware adapter.
//! - `parallel`: Enable CPU data-parallelism (rayon) for query-parallel
//!   estimator loops. Use it for GPU-less builds or below the GPU size gate.
//! - `kernel-runtime`: Enable the runtime-dimensional kernel measure API
//!   (`estimators::approaches::kernel::runtime`). Off by default so core
//!   consumers do not compile the 32 const-generic runtime dispatch
//!   monomorphizations; intended for language bindings and dynamic-dimension
//!   callers.
//! - `expfam-runtime`: Enable the runtime-dimensional exponential-family API
//!   (`estimators::approaches::expfam::runtime`): KL entropy/cross-entropy;
//!   Rényi/Tsallis entropy, cross-entropy, MI, CMI, TE and CTE. KSG MI, CMI,
//!   TE and CTE (with runtime TE/CTE histories and step size). Includes
//!   structured errors, validated configs, runtime Minkowski metrics and
//!   optional seeded noise for KL, KSG, Rényi and Tsallis measures. Off by
//!   default to avoid the 32 const-K dispatch monomorphizations.
//!
//! `gpu` and `parallel` are opt-in and produce identical results to the plain
//! CPU path; when both are enabled the GPU tier decides first and `parallel`
//! only covers the CPU fallback. See the [Acceleration guide](crate::guide::performance)
//! for the selection guidance and thread-count control.
//!
//! # Python Compatibility
//!
//! This crate is designed to be a high-performance Rust backend for the
//! [infomeasure](https://github.com/cbueth/infomeasure) Python package, maintaining
//! API parity while providing significant performance improvements.
//!
//! # Guides
//!
//! - [Estimator Usage Guide](crate::guide::estimator_usage) - How to use this crate
//! - [Estimator Selection Guide](crate::guide::estimator_selection) - Choosing the right estimator
//! - [Acceleration Guide](crate::guide::performance) - GPU (wgpu) vs CPU parallelism (rayon)
//!
//! For more details on the theory behind these measures, see the Python package documentation.
//!
//! # Performance
//!
//! Performance benchmarks are documented in the [guide::benchmarks] section.
//! Interactive charts comparing Rust vs Python are available at
//! <https://infomeasure.org/benchmarks/>.

pub mod estimators;
pub mod guide;
