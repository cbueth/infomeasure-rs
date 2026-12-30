// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Core traits for information-theoretic estimators.
//!
//! This module defines the fundamental interfaces that all estimators in the
//! `infomeasure` crate implement. These traits allow for a unified way to
//! extract results and interact with different algorithmic approaches.
//!
//! ## Core Results
//! - [`GlobalValue`]: The primary interface for obtaining a single scalar measure (e.g. total MI).
//! - [`LocalValues`]: Interface for obtaining pointwise/local values for each sample.
//! - [`OptionalLocalValues`]: A fallible variant for estimators that may not support local values.
//!
//! ## Mathematical Operations
//! - [`JointEntropy`]: Interface for estimators that can compute joint entropy of multiple variables.
//! - [`CrossEntropy`]: Interface for computing cross-entropy $H(P||Q)$ between distributions.
//! - [`MutualInformationTrait`]: Functional interface for computing MI directly.
//! - [`ConditionalMutualInformationTrait`]: Functional interface for computing CMI directly.
//!
//! ## Estimator Markers
//! These traits identify the type of measure an estimator instance represents:
//! - [`MutualInformationEstimator`]
//! - [`ConditionalMutualInformationEstimator`]
//! - [`TransferEntropyEstimator`]
//! - [`ConditionalTransferEntropyEstimator`]

use ndarray::Array1;
use rustc_hash::FxHashMap;

/// Interface for estimators that provide a single global value.
///
/// ## Theory
///
/// The global value represents the aggregate information-theoretic measure over the entire dataset.
/// For most measures based on Shannon entropy, the global value is defined as the expected value:
///
/// $$G = \mathbb{E}[L(X)] = \int P(x) L(x) \, dx$$
///
/// where $L(x)$ is the local (pointwise) information contribution.
///
/// ## Crate Architecture
///
/// `GlobalValue` is the most fundamental result trait in the `infomeasure` crate. All estimator
/// structs implement this trait to provide a unified way to extract the final scalar result,
/// regardless of the underlying estimation approach (Discrete, Kernel, KSG, etc.).
///
/// ## See Also
/// - [Estimator Usage Guide](crate::guide::estimator_usage) — How to use estimators
/// - [`LocalValues`] — For pointwise information contributions
pub trait GlobalValue {
    /// Compute and return the global value of the measure (e.g. MI in nats).
    fn global_value(&self) -> f64;
}

/// Interface for estimators that provide local (pointwise) values for each sample.
///
/// ## Theory
///
/// Local values (also known as pointwise or specific information) characterize the information
/// contribution associated with individual data points. For Shannon-based measures, the
/// global value is the expected value (average) of these local values.
///
/// For example, the local mutual information $i(x; y)$ is:
///
/// $$i(x; y) = \log \frac{p(x, y)}{p(x)p(y)}$$
///
/// and the global mutual information is $I(X; Y) = \mathbb{E}[i(x; y)]$.
///
/// ## Crate Architecture
///
/// Many estimators in this crate (especially Discrete and Kernel-based ones) can provide
/// per-sample results. This is useful for detecting outliers, analyzing temporal dynamics
/// in time series, or computing local MI for feature selection.
///
/// Requesting local values neither changes the global value nor depends on
/// whether [`GlobalValue::global_value`] was called before. Estimators whose
/// construction retains no per-observation data (borrowed-slice, counts-based,
/// or inherently global-only estimators) report `supports_local() == false` via
/// [`OptionalLocalValues`]; prefer
/// [`OptionalLocalValues::local_values_opt`] when support is not known
/// statically.
///
/// The infallible `local_values()` method is only contractually valid for
/// estimators that support locals. Borrowed-slice and counts-based
/// constructions **panic** with an explanatory message if `local_values()` is
/// called directly (including through [`global_from_local`](Self::global_from_local)),
/// rather than returning a misleading empty array. Call
/// [`OptionalLocalValues::supports_local`] first or use
/// [`OptionalLocalValues::local_values_opt`] for a fallible result. Owned
/// local-capable estimators keep returning their per-sample values as before.
///
/// ## See Also
/// - [Local Mutual Information](crate::guide::mutual_information#local-mi) — Conceptual guide
/// - [`GlobalValue`] — The aggregate measure
pub trait LocalValues: GlobalValue {
    /// Compute and return the local values of the measure as an `Array1<f64>`.
    ///
    /// # Panics
    ///
    /// Borrowed-slice and counts-based constructions retain no per-sample
    /// sequence and panic if this method is called directly. Use
    /// [`OptionalLocalValues::local_values_opt`] or check
    /// [`OptionalLocalValues::supports_local`] first.
    fn local_values(&self) -> Array1<f64>;

    /// Derive global_value as the mean of local values.
    ///
    /// # Panics
    ///
    /// Panics if local values are unavailable/empty; check
    /// [`OptionalLocalValues::supports_local`] before calling this helper on an
    /// estimator whose local support is not statically known.
    fn global_from_local(&self) -> f64 {
        let local_vals = self.local_values();
        local_vals.mean().expect(
            "Local values are unavailable or empty; check OptionalLocalValues::supports_local() first.",
        )
    }
}

/// Optional interface for estimators that may not support local values.
///
/// ## Crate Architecture
///
/// Not all estimation algorithms can efficiently or meaningfully provide local values.
/// For example, some complex bias-corrected discrete estimators or certain high-dimensional
/// KSG variants might only produce a global aggregate.
///
/// This trait provides a fallible way to request local values, allowing generic code to
/// handle estimators that do not support them gracefully.
///
/// ## Global/Local Contract
///
/// Support is a property of the constructed estimator and does not change with
/// call order:
///
/// - Calling [`GlobalValue::global_value`] first never disables local values;
///   calling local extraction first never consumes or alters the global value.
/// - Estimators that do not support locals report
///   [`supports_local`](Self::supports_local) as `false` and return an explicit
///   `Err` from [`local_values_opt`](Self::local_values_opt) in every call
///   order, rather than an empty or partial array.
/// - This includes inherently global-only approaches and every borrowed-slice,
///   known-alphabet-borrowed, or counts-based (`DiscreteCounts`) construction:
///   those constructors retain no per-observation sequence, so they are
///   global-value-only even when the owned constructor supports locals. Use the
///   owned constructor if local values are required.
/// - Results are deterministic and repeatable; requesting the same value twice
///   returns the same result.
pub trait OptionalLocalValues {
    /// Returns true if the estimator instance supports local value extraction.
    fn supports_local(&self) -> bool;
    /// Fallible extraction of local values.
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str>;
}

/// Interface for estimators that support cross-entropy $H(P \parallel Q)$.
///
/// ## Theory
///
/// Cross-entropy measures the average number of bits (or nats) needed to identify an event
/// from a set of possibilities, if a coding scheme is used based on a distribution $Q$,
/// rather than the "true" distribution $P$:
///
/// $$H(P \parallel Q) = -\mathbb{E}_P[\log Q(X)]$$
///
/// ## See Also
/// - [Cross-Entropy Guide](crate::guide::cross_entropy) — Detailed theory and properties
pub trait CrossEntropy<Rhs = Self> {
    /// Compute the cross-entropy between this distribution (P) and another (Q).
    fn cross_entropy(&self, other: &Rhs) -> f64;
}

/// Interface for estimators that expose a normalized probability mass function
/// over a finite discrete support.
///
/// ## Theory
///
/// A probability mass function (pmf) assigns a probability to every symbol in
/// the estimator's alphabet, with $\sum_x p(x) = 1$. Exposing it lets composite
/// measures such as the Jensen–Shannon divergence form a *mixture distribution*
/// $M = \sum_i \pi_i P_i$ over the union of the supports.
///
/// ## Crate Architecture
///
/// This trait is deliberately implemented only for estimators where a mixture
/// distribution is mathematically meaningful: the discrete family
/// ([`DiscreteEntropy`](crate::estimators::approaches::discrete::mle::DiscreteEntropy),
/// [`BayesEntropy`](crate::estimators::approaches::discrete::bayes::BayesEntropy),
/// [`ShrinkEntropy`](crate::estimators::approaches::discrete::shrink::ShrinkEntropy))
/// and [`OrdinalEntropy`](crate::estimators::approaches::ordinal::ordinal_estimator::OrdinalEntropy).
/// Bias-corrected variants such as Miller–Madow, and the differential/continuous
/// estimators (kernel is pooled separately), intentionally do not implement it.
///
/// ## See Also
/// - [JSD Guide](crate::guide::jsd) — Mixture-based divergence
pub trait ProbabilityMass {
    /// Symbol type of the discrete alphabet.
    ///
    /// Keys are returned by value from an owned map, so implementations do not
    /// need to be `Copy`. This allows canonical ordinal pattern keys whose
    /// exact representation may own a slice for long single-window patterns.
    type Key: std::hash::Hash + Eq;
    /// Normalized probabilities $p(x)$ over the estimator's support.
    fn pmf(&self) -> FxHashMap<Self::Key, f64>;
}

/// Interface for estimators that support joint entropy $H(X_1, X_2, \dots, X_n)$.
///
/// ## Theory
///
/// Joint entropy measures the uncertainty associated with a set of variables together:
///
/// $$H(X_1, \ldots, X_n) = -\sum_{x_1} \ldots \sum_{x_n} p(x_1, \ldots, x_n) \log p(x_1, \ldots, x_n)$$
///
/// ## Crate Architecture
///
/// This trait defines the functional interface for computing joint entropy. It is
/// typically implemented by factory-like structs that perform a one-shot calculation
/// without necessarily instantiating a persistent estimator object.
///
/// ## See Also
/// - [Entropy Guide](crate::guide::entropy) — Theoretical background
pub trait JointEntropy {
    /// Data type for a single series/variable.
    type Source;
    /// Additional parameters for the estimator.
    type Params;

    /// Compute the joint entropy of multiple variables.
    fn joint_entropy(series: &[Self::Source], params: Self::Params) -> f64;
}

/// Interface for estimators that support Mutual Information $I(X_1; X_2; \dots; X_n)$.
///
/// ## Theory
///
/// Mutual Information (MI) quantifies the amount of information obtained about one
/// random variable through observing the others:
///
/// $$I(X_1; \ldots; X_n) = \sum H(X_i) - H(X_1, \ldots, X_n)$$
///
/// ## See Also
/// - [Mutual Information Guide](crate::guide::mutual_information) — Conceptual background
pub trait MutualInformationTrait {
    /// Data type for a single series/variable.
    type Source;
    /// Additional parameters for the estimator.
    type Params;

    /// Compute the mutual information of multiple variables.
    fn mutual_information(series: &[Self::Source], params: Self::Params) -> f64;
}

/// Interface for estimators that support Conditional Mutual Information $I(X_1; \dots; X_n | Z)$.
///
/// ## Theory
///
/// Conditional Mutual Information (CMI) measures the expected mutual information of
/// $X$ and $Y$ given the value of $Z$:
///
/// $$I(X; Y \mid Z) = \mathbb{E}_Z [I(X; Y \mid Z=z)]$$
///
/// ## See Also
/// - [Conditional MI Guide](crate::guide::cond_mi) — Theoretical details
pub trait ConditionalMutualInformationTrait {
    /// Data type for a single series/variable.
    type Source;
    /// Data type for the conditioning variable(s).
    type Cond;
    /// Additional parameters for the estimator.
    type Params;

    /// Compute the conditional mutual information.
    fn cmi(series: &[Self::Source], cond: &Self::Cond, params: Self::Params) -> f64;
}

/// Marker trait for Mutual Information estimator instances.
///
/// This trait combines [`GlobalValue`] and [`OptionalLocalValues`] to represent a complete
/// MI estimator instance. It can be used as a trait bound for functions that operate on
/// any MI estimator.
pub trait MutualInformationEstimator: GlobalValue + OptionalLocalValues {}

/// Marker trait for Conditional Mutual Information estimator instances.
///
/// This trait combines [`GlobalValue`] and [`OptionalLocalValues`] to represent a complete
/// CMI estimator instance.
pub trait ConditionalMutualInformationEstimator: GlobalValue + OptionalLocalValues {}

/// Marker trait for Transfer Entropy estimator instances.
///
/// This trait combines [`GlobalValue`] and [`OptionalLocalValues`] to represent a complete
/// TE estimator instance.
pub trait TransferEntropyEstimator: GlobalValue + OptionalLocalValues {}

/// Marker trait for Conditional Transfer Entropy estimator instances.
///
/// This trait combines [`GlobalValue`] and [`OptionalLocalValues`] to represent a complete
/// CTE estimator instance.
pub trait ConditionalTransferEntropyEstimator: GlobalValue + OptionalLocalValues {}
