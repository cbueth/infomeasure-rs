// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dense direct discrete mutual information for small alphabets.
//!
//! The generic [`DiscreteMutualInformation`] reduces every marginal and the
//! joint into separate entropy estimators (hash maps). When the joint alphabet
//! is small the whole measure can instead be computed from dense count arrays:
//! `I(X1; …; Xn) = Σ H(Xi) − H(X1, …, Xn)`.
//!
//! See [`DenseCmiBuilder`](super::DenseCmiBuilder) for the timing-optimised
//! builder pattern shared by both measures: [`DenseMiBuilder::with_alphabet`]
//! skips the min/max scan by validating a declared alphabet up front while
//! keeping the counting hot path branch-free (falling back to the inferred
//! path on invalid codes), and [`DenseMiBuilder::global_only`] retains no
//! inputs.
//!
//! [`DiscreteMutualInformation`]: super::DiscreteMutualInformation

use crate::estimators::approaches::discrete::DiscreteMutualInformation;
use crate::estimators::approaches::discrete::discrete_utils::validate_declared_alphabet;
use crate::estimators::approaches::discrete::mle::DiscreteEntropy;
use crate::estimators::traits::{GlobalValue, MutualInformationEstimator, OptionalLocalValues};
use ndarray::{Array1, ArrayView1};
use std::borrow::Cow;

/// Largest dense joint table built for the direct path. Above this the caller
/// falls back to the generic entropy-summation estimator.
const DENSE_MI_CAP: u128 = 1 << 20;

/// Number of variables above which the direct path bails out.
const MAX_DENSE_VARS: usize = 16;

/// Layout of a dense MI over contiguous code columns (one column per variable).
///
/// Dimensions are stack arrays: the dense path is per-call and was otherwise
/// dominated by small heap allocations for the tiny per-variable vectors.
struct DenseMiPlan {
    n: usize,
    n_vars: usize,
    col_min: [i32; MAX_DENSE_VARS],
    var_range: [usize; MAX_DENSE_VARS],
    var_joint_stride: [usize; MAX_DENSE_VARS],
    marginal_off: [usize; MAX_DENSE_VARS],
    joint_len: usize,
    marginal_len: usize,
}

impl DenseMiPlan {
    fn new(cols: &[&[i32]], alphabet: Option<usize>) -> Option<Self> {
        if cols.is_empty() || cols.len() > MAX_DENSE_VARS {
            return None;
        }
        let n = cols[0].len();
        if n == 0 || cols.iter().any(|c| c.len() != n) {
            return None;
        }
        let n_vars = cols.len();
        let mut col_min = [0i32; MAX_DENSE_VARS];
        let mut var_range = [0usize; MAX_DENSE_VARS];
        for (i, col) in cols.iter().enumerate() {
            let (mn, rng) = match alphabet {
                Some(0) => return None,
                Some(k) => (0i32, k),
                None => {
                    let (mn, mx) = col
                        .iter()
                        .fold((i32::MAX, i32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
                    if mn == i32::MAX {
                        return None;
                    }
                    (mn, (mx as i64 - mn as i64 + 1) as usize)
                }
            };
            col_min[i] = mn;
            var_range[i] = rng;
        }

        let mut cap: u128 = 1;
        for &r in &var_range[..n_vars] {
            cap = cap.checked_mul(r as u128)?;
            if cap > DENSE_MI_CAP {
                return None;
            }
        }
        let joint_len = cap as usize;

        // Validate the declared 0-based alphabet once, before any count table
        // is allocated. The cap above keeps `k` within `DENSE_MI_CAP`.
        if let Some(k) = alphabet
            && !validate_declared_alphabet(cols, k)
        {
            return None;
        }

        let mut var_joint_stride = [0usize; MAX_DENSE_VARS];
        let mut acc = 1usize;
        for i in 0..n_vars {
            var_joint_stride[i] = acc;
            acc = acc.saturating_mul(var_range[i]);
        }
        let mut marginal_off = [0usize; MAX_DENSE_VARS];
        let mut marginal_len = 0usize;
        for i in 0..n_vars {
            marginal_off[i] = marginal_len;
            marginal_len += var_range[i];
        }

        Some(Self {
            n,
            n_vars,
            col_min,
            var_range,
            var_joint_stride,
            marginal_off,
            joint_len,
            marginal_len,
        })
    }
}

struct DenseMiCounts {
    joint: Vec<u32>,
    marginal: Vec<u32>,
    global: f64,
}

/// One fused pass: mixed-radix joint code and per-variable marginal counts,
/// then `Σ H(Xi) − H(X1, …, Xn)` over the dense cells. Declared alphabets
/// were validated in `DenseMiPlan::new`, so no code can be out of range here.
#[allow(clippy::needless_range_loop)]
fn count_mi(cols: &[&[i32]], plan: &DenseMiPlan) -> DenseMiCounts {
    let mut joint = vec![0u32; plan.joint_len];
    let mut marginal = vec![0u32; plan.marginal_len];

    // Bivariate MI: the dominant shape. Hoist both slices and unroll the loop.
    if plan.n_vars == 2 {
        let (c0, c1) = (cols[0], cols[1]);
        let (m0, m1) = (plan.col_min[0], plan.col_min[1]);
        let (o0, o1) = (plan.marginal_off[0], plan.marginal_off[1]);
        let s1 = plan.var_joint_stride[1];
        for t in 0..plan.n {
            let x = (c0[t] - m0) as usize;
            let y = (c1[t] - m1) as usize;
            joint[x + y * s1] += 1;
            marginal[o0 + x] += 1;
            marginal[o1 + y] += 1;
        }
    } else {
        for t in 0..plan.n {
            let mut jidx = 0usize;
            for i in 0..plan.n_vars {
                let code = (cols[i][t] - plan.col_min[i]) as usize;
                jidx += code * plan.var_joint_stride[i];
                marginal[plan.marginal_off[i] + code] += 1;
            }
            joint[jidx] += 1;
        }
    }

    let n = plan.n as f64;
    let entropy = |counts: &[u32]| -> f64 {
        let mut h = 0.0;
        for &c in counts {
            if c > 0 {
                let p = c as f64 / n;
                h -= p * p.ln();
            }
        }
        h
    };
    let mut h_marginals = 0.0;
    for i in 0..plan.n_vars {
        let off = plan.marginal_off[i];
        h_marginals += entropy(&marginal[off..off + plan.var_range[i]]);
    }
    let global = h_marginals - entropy(&joint);
    DenseMiCounts {
        joint,
        marginal,
        global,
    }
}

/// Dense direct discrete mutual information state (retains inputs for local
/// values).
pub(crate) struct DenseMi {
    plan: DenseMiPlan,
    /// All input columns, concatenated; variable `i` is column `i * n`.
    vals: Vec<i32>,
    joint_counts: Vec<u32>,
    marginal_counts: Vec<u32>,
    global: f64,
}

impl DenseMi {
    /// Build from `ndarray` columns (one variable each). Non-contiguous views
    /// are materialised.
    pub(crate) fn new(series: &[ArrayView1<i32>]) -> Option<Self> {
        let n = series.first()?.len();
        if n == 0 {
            return None;
        }
        let mut cols: Vec<Cow<[i32]>> = Vec::with_capacity(series.len());
        for v in series {
            if v.len() != n {
                return None;
            }
            match v.as_slice() {
                Some(s) => cols.push(Cow::Borrowed(s)),
                None => cols.push(Cow::Owned(v.iter().copied().collect())),
            }
        }
        let refs: Vec<&[i32]> = cols.iter().map(|c| &**c).collect();
        Self::from_columns(&refs, None)
    }

    pub(crate) fn from_columns(cols: &[&[i32]], alphabet: Option<usize>) -> Option<Self> {
        let plan = DenseMiPlan::new(cols, alphabet)?;
        let counts = count_mi(cols, &plan);
        let mut vals = Vec::with_capacity(cols.len() * plan.n);
        for c in cols {
            vals.extend_from_slice(c);
        }
        Some(Self {
            plan,
            vals,
            joint_counts: counts.joint,
            marginal_counts: counts.marginal,
            global: counts.global,
        })
    }

    pub(crate) fn global_value(&self) -> f64 {
        self.global
    }

    /// The input columns (one per variable), recovered for resampling.
    pub(crate) fn columns(&self) -> Vec<Array1<i32>> {
        (0..self.plan.n_vars)
            .map(|i| Array1::from(self.vals[i * self.plan.n..(i + 1) * self.plan.n].to_vec()))
            .collect()
    }

    fn local_at(&self, t: usize) -> f64 {
        let mut jidx = 0usize;
        let mut denom = 0.0;
        for i in 0..self.plan.n_vars {
            let code = (self.vals[i * self.plan.n + t] - self.plan.col_min[i]) as usize;
            jidx += code * self.plan.var_joint_stride[i];
            denom += (self.marginal_counts[self.plan.marginal_off[i] + code] as f64).ln();
        }
        let n = self.plan.n as f64;
        (self.joint_counts[jidx] as f64).ln() - denom + (self.plan.n_vars as f64 - 1.0) * n.ln()
    }

    pub(crate) fn local_values(&self) -> Array1<f64> {
        let mut out = Array1::zeros(self.plan.n);
        for t in 0..self.plan.n {
            out[t] = self.local_at(t);
        }
        out
    }
}

/// Bivariate global MI: count **only the joint** in one tight pass, then recover
/// the two marginals and `H(joint)` in a single walk over the joint table.
///
/// Integer counts are identical to the general path and `H(joint)` is summed in
/// the same order, so the value is bit-for-bit the same; the hot loop does one
/// indexed increment per sample instead of three, and no separate data pass is
/// needed for the marginals. Declared alphabets were validated in
/// `DenseMiPlan::new` before any table allocation.
fn count_mi_bivariate_global(cols: &[&[i32]], plan: &DenseMiPlan) -> f64 {
    let (c0, c1) = (cols[0], cols[1]);
    let (m0, m1) = (plan.col_min[0], plan.col_min[1]);
    let k0 = plan.var_range[0];
    let k1 = plan.var_range[1];
    let stride = plan.var_joint_stride[1];

    // One indexed increment per sample. When `min == 0` (always true for a
    // declared alphabet, and common for inferred columns) the offsets are zero,
    // so skip the per-sample subtraction entirely. Zipping the two slices lets
    // the compiler drop the per-element bounds checks on the inputs.
    let mut joint = vec![0u32; plan.joint_len];
    if m0 == 0 && m1 == 0 {
        debug_assert_eq!(plan.joint_len, k0 * k1);
        debug_assert_eq!(stride, k0);
        for (&a, &b) in c0.iter().zip(c1.iter()) {
            let (x, y) = (a as usize, b as usize);
            // SAFETY: declared alphabets were validated in `DenseMiPlan::new`;
            // inferred ranges were observed from the data. Either way
            // `0 <= a < k0` and `0 <= b < k1`, and
            // `joint.len() == k0 * k1` with `stride == k0`, so
            // `x + y * stride < joint.len()`.
            unsafe {
                *joint.get_unchecked_mut(x + y * stride) += 1;
            }
        }
    } else {
        for (&a, &b) in c0.iter().zip(c1.iter()) {
            joint[(a - m0) as usize + (b - m1) as usize * stride] += 1;
        }
    }

    // Marginals are sums of the joint rows/columns; `H(joint)` is accumulated in
    // the same row-major order the general path uses. One combined buffer keeps
    // the allocation count identical to the general path.
    let n = plan.n as f64;
    let mut marginal = vec![0u32; k0 + k1];
    let mut h_joint = 0.0_f64;
    for y in 0..k1 {
        let row = &joint[y * stride..y * stride + k0];
        let mut row_sum = 0u32;
        for (x, &c) in row.iter().enumerate() {
            if c != 0 {
                row_sum += c;
                marginal[x] += c;
                let p = c as f64 / n;
                h_joint -= p * p.ln();
            }
        }
        marginal[k0 + y] = row_sum;
    }

    let entropy = |counts: &[u32]| -> f64 {
        let mut h = 0.0;
        for &c in counts {
            if c > 0 {
                let p = c as f64 / n;
                h -= p * p.ln();
            }
        }
        h
    };
    entropy(&marginal[..k0]) + entropy(&marginal[k0..]) - h_joint
}

/// Dense direct MI average without retaining inputs.
pub(crate) fn dense_mi_global(cols: &[&[i32]], alphabet: Option<usize>) -> Option<f64> {
    let plan = DenseMiPlan::new(cols, alphabet)?;
    Some(if plan.n_vars == 2 {
        count_mi_bivariate_global(cols, &plan)
    } else {
        count_mi(cols, &plan).global
    })
}

/// Builder for the dense direct discrete-MLE mutual information.
///
/// Obtain one from [`MutualInformation::mi_discrete_mle`]. Borrows the raw
/// integer code columns, so construction never clones the inputs. Terminate
/// with [`build`](Self::build) (local-value-capable) or
/// [`global_only`](Self::global_only) (value-only, retains no inputs and does
/// not implement [`LocalValues`](crate::estimators::traits::LocalValues)).
///
/// [`MutualInformation::mi_discrete_mle`]: crate::estimators::mutual_information::MutualInformation::mi_discrete_mle
pub struct DenseMiBuilder<'a> {
    cols: Vec<&'a [i32]>,
    alphabet: Option<usize>,
}

impl<'a> DenseMiBuilder<'a> {
    /// Build from flat raw code columns (one variable each).
    pub fn new(series: &[&'a [i32]]) -> Self {
        Self {
            cols: series.to_vec(),
            alphabet: None,
        }
    }

    /// Declare a known per-column alphabet (`states`), skipping the min/max
    /// scan. Every column must hold codes in `0..alphabet`.
    ///
    /// Codes are validated against the declared range in a branchless pass
    /// before the hot counting loops, which therefore carry no per-sample
    /// bounds branch. If any code is negative or `>= alphabet` (or
    /// `alphabet == 0`), the builder **falls back** to the
    /// inferred-alphabet/generic path and still returns the correct value; it
    /// never treats out-of-range codes as valid states or indexes out of
    /// bounds.
    pub fn with_alphabet(mut self, alphabet: usize) -> Self {
        self.alphabet = Some(alphabet);
        self
    }

    /// Finish as a global-only estimator (inputs are consumed by the counting
    /// pass and nothing is retained).
    pub fn global_only(self) -> DenseMiGlobal {
        let global = match dense_mi_global(&self.cols, self.alphabet) {
            Some(g) => g,
            None => self.generic_estimate().global_value(),
        };
        DenseMiGlobal { global }
    }

    /// Finish as the local-value-capable estimator.
    pub fn build(self) -> DiscreteMutualInformation<DiscreteEntropy> {
        match DenseMi::from_columns(&self.cols, self.alphabet) {
            Some(dense) => DiscreteMutualInformation::from_dense(dense),
            None => self.generic_estimate(),
        }
    }

    fn generic_estimate(self) -> DiscreteMutualInformation<DiscreteEntropy> {
        let series: Vec<Array1<i32>> = self.cols.iter().map(|c| Array1::from(c.to_vec())).collect();
        DiscreteMutualInformation::new(&series, DiscreteEntropy::new)
    }
}

/// Global-only dense MI result.
///
/// Deliberately does **not** implement [`LocalValues`](crate::estimators::traits::LocalValues):
/// a global-only construction retains no per-sample inputs.
pub struct DenseMiGlobal {
    global: f64,
}

impl GlobalValue for DenseMiGlobal {
    fn global_value(&self) -> f64 {
        self.global
    }
}

impl OptionalLocalValues for DenseMiGlobal {
    fn supports_local(&self) -> bool {
        false
    }

    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        Err("global-only estimator does not retain local values")
    }
}

impl MutualInformationEstimator for DenseMiGlobal {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_alphabet_boundary_codes_stay_on_dense_path() {
        let n = 64;
        for alphabet in [1usize, 2, 4, 17] {
            let top = alphabet as i32 - 1;
            let column = |offset: usize| -> Vec<i32> {
                (0..n)
                    .map(|i| match (i + offset) % 3 {
                        0 => 0,
                        1 => top,
                        _ => (i % alphabet) as i32,
                    })
                    .collect()
            };
            let x = column(0);
            let y = column(1);
            let cols = [x.as_slice(), y.as_slice()];

            let plan = DenseMiPlan::new(&cols, Some(alphabet))
                .unwrap_or_else(|| panic!("boundary alphabet {alphabet} rejected"));
            assert_eq!(plan.var_range[0], alphabet);
            assert_eq!(plan.var_range[1], alphabet);
            let counts = count_mi(&cols, &plan);
            assert_eq!(counts.joint.iter().sum::<u32>() as usize, n);
            assert!(counts.global.is_finite());
            assert!(DenseMi::from_columns(&cols, Some(alphabet)).is_some());
            assert!(dense_mi_global(&cols, Some(alphabet)).is_some());

            let mut negative = x.clone();
            negative[0] = -1;
            let neg_cols = [negative.as_slice(), y.as_slice()];
            assert!(DenseMiPlan::new(&neg_cols, Some(alphabet)).is_none());
            assert!(dense_mi_global(&neg_cols, Some(alphabet)).is_none());

            let mut out_of_range = x.clone();
            out_of_range[0] = top + 1;
            let oob_cols = [out_of_range.as_slice(), y.as_slice()];
            assert!(DenseMiPlan::new(&oob_cols, Some(alphabet)).is_none());
            assert!(dense_mi_global(&oob_cols, Some(alphabet)).is_none());
        }
    }
}
