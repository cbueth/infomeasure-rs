// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Validated empirical support/count input for global-only discrete estimators.
//!
//! A [`DiscreteCounts`] stores a mapping from unique integer labels to positive
//! observation counts without retaining the raw observation sequence. This is
//! the input expected from callers (for example a language binding) that have
//! already factorized labels and counted frequencies.

use std::fmt;

use rustc_hash::FxHashSet;

/// A validated empirical discrete distribution given by unique support labels
/// and their positive observation counts.
///
/// Construct one with [`DiscreteCounts::try_new`]; the validation guarantees
/// that the two slices are aligned, non-empty, contain no duplicate labels, have
/// no zero counts, and that the total observation count neither overflows
/// `usize` nor exceeds `i64::MAX`.
///
/// The representation is independent of the crate's internal hash-map types
/// and can be reused to build several global-only estimators (for example both
/// sides of a cross-entropy calculation) without recounting raw samples.
///
/// # Example
///
/// ```rust
/// use infomeasure::estimators::approaches::discrete::DiscreteCounts;
/// use infomeasure::estimators::approaches::discrete::mle::DiscreteEntropy;
/// use infomeasure::estimators::traits::GlobalValue;
///
/// let counts = DiscreteCounts::try_new(&[-1, 7], &[3, 1]).unwrap();
/// let entropy = DiscreteEntropy::from_counts(&counts).global_value();
/// // Binary distribution with p = (3/4, 1/4).
/// let expected = -(0.75 * (0.75_f64).ln() + 0.25 * (0.25_f64).ln());
/// assert!((entropy - expected).abs() < 1e-12);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscreteCounts {
    labels: Vec<i32>,
    counts: Vec<usize>,
    total: usize,
}

/// Validation errors returned by [`DiscreteCounts::try_new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiscreteCountsError {
    /// The labels and counts slices have different lengths.
    LengthMismatch {
        /// Number of labels.
        labels: usize,
        /// Number of counts.
        counts: usize,
    },
    /// No labels/counts were supplied.
    Empty,
    /// Entry `index` has a zero count; only observed support labels are valid.
    ZeroCount {
        /// Position of the zero count in the input slices.
        index: usize,
    },
    /// The label `label` appears more than once.
    DuplicateLabel {
        /// The duplicated label.
        label: i32,
    },
    /// The sum of the counts overflows `usize` or exceeds `i64::MAX`.
    TotalOverflow,
}

impl fmt::Display for DiscreteCountsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { labels, counts } => write!(
                f,
                "labels and counts must have the same length (got {labels} labels and {counts} counts)"
            ),
            Self::Empty => write!(f, "labels and counts must not be empty"),
            Self::ZeroCount { index } => {
                write!(f, "count at index {index} must be positive")
            }
            Self::DuplicateLabel { label } => {
                write!(f, "duplicate label {label} in support")
            }
            Self::TotalOverflow => {
                write!(
                    f,
                    "total observation count overflows usize or exceeds i64::MAX"
                )
            }
        }
    }
}

impl std::error::Error for DiscreteCountsError {}

impl DiscreteCounts {
    /// Validate and copy support labels and counts.
    ///
    /// # Errors
    ///
    /// Returns a [`DiscreteCountsError`] if the slices have mismatched lengths,
    /// are empty, contain a zero count or duplicate label, or if the summed
    /// count overflows `usize` or exceeds `i64::MAX`.
    pub fn try_new(labels: &[i32], counts: &[usize]) -> Result<Self, DiscreteCountsError> {
        let total = validate_counts(labels, counts)?;
        Ok(Self {
            labels: labels.to_vec(),
            counts: counts.to_vec(),
            total,
        })
    }

    /// Validate owned support labels and counts, taking ownership of both
    /// vectors without an extra K-sized copy.
    ///
    /// Applies the same validation as [`Self::try_new`].
    ///
    /// # Example
    ///
    /// ```rust
    /// use infomeasure::estimators::approaches::discrete::DiscreteCounts;
    ///
    /// let counts = DiscreteCounts::try_from_vec(vec![-1, 4], vec![2, 3]).unwrap();
    /// assert_eq!(counts.total(), 5);
    /// assert_eq!(counts.labels(), &[-1, 4]);
    /// ```
    pub fn try_from_vec(labels: Vec<i32>, counts: Vec<usize>) -> Result<Self, DiscreteCountsError> {
        let total = validate_counts(&labels, &counts)?;
        Ok(Self {
            labels,
            counts,
            total,
        })
    }

    /// The unique support labels in input order.
    pub fn labels(&self) -> &[i32] {
        &self.labels
    }

    /// The positive observation counts aligned with [`Self::labels`].
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// Number of support labels (the observed alphabet size $K$).
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    /// Returns `false`; a valid [`DiscreteCounts`] always has at least one
    /// support label.
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Total number of observations $N = \sum_i n_i$.
    pub fn total(&self) -> usize {
        self.total
    }
}

fn validate_counts(labels: &[i32], counts: &[usize]) -> Result<usize, DiscreteCountsError> {
    if labels.len() != counts.len() {
        return Err(DiscreteCountsError::LengthMismatch {
            labels: labels.len(),
            counts: counts.len(),
        });
    }
    if labels.is_empty() {
        return Err(DiscreteCountsError::Empty);
    }

    let mut seen = FxHashSet::with_capacity_and_hasher(labels.len(), Default::default());
    let mut total = 0usize;
    for (index, (&label, &count)) in labels.iter().zip(counts.iter()).enumerate() {
        if !seen.insert(label) {
            return Err(DiscreteCountsError::DuplicateLabel { label });
        }
        if count == 0 {
            return Err(DiscreteCountsError::ZeroCount { index });
        }
        total = total
            .checked_add(count)
            .ok_or(DiscreteCountsError::TotalOverflow)?;
    }
    // Several estimators cast the total to `i64` (e.g. ANSB coincidences).
    if total as u128 > i64::MAX as u128 {
        return Err(DiscreteCountsError::TotalOverflow);
    }
    Ok(total)
}
