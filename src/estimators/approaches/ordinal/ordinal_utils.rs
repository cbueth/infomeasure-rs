// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::Array1;
use rustc_hash::FxHashMap;

/// Canonical key identifying an ordinal pattern.
///
/// Keys encode the permutation length and an exact permutation identity.
/// Ordinary window keys use the estimator order as their length, so different
/// orders normally do not merge. The Python single-window path keys by the full
/// series argsort, so a single-window pattern can share a length and key with
/// another estimator whose pattern length matches that series length. This
/// matches Python tuple-key identity. Permutations up to length 20 use their
/// Lehmer code. Longer single-window permutations use the exact argsort
/// sequence because a factorial-ranked code would not fit in a `u64`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OrdinalPatternKey {
    repr: OrdinalPatternKeyRepr,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum OrdinalPatternKeyRepr {
    Lehmer { length: usize, code: u64 },
    Sequence(Box<[u32]>),
}

impl OrdinalPatternKey {
    /// Build a canonical key from a Lehmer code of a given pattern length.
    pub(crate) fn from_lehmer(length: usize, code: u64) -> Self {
        Self {
            repr: OrdinalPatternKeyRepr::Lehmer { length, code },
        }
    }

    /// Build a canonical key from an argsort permutation.
    pub(crate) fn from_permutation(perm: &[usize]) -> Self {
        if perm.len() <= 20 {
            Self::from_lehmer(perm.len(), lehmer_code(perm))
        } else {
            Self {
                repr: OrdinalPatternKeyRepr::Sequence(perm.iter().map(|&i| i as u32).collect()),
            }
        }
    }

    /// Number of elements in the underlying permutation pattern.
    pub fn len(&self) -> usize {
        match &self.repr {
            OrdinalPatternKeyRepr::Lehmer { length, .. } => *length,
            OrdinalPatternKeyRepr::Sequence(sequence) => sequence.len(),
        }
    }

    /// Whether the underlying permutation pattern has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Lehmer code when the pattern length is at most 20.
    pub fn lehmer_code(&self) -> Option<u64> {
        match &self.repr {
            OrdinalPatternKeyRepr::Lehmer { code, .. } => Some(*code),
            OrdinalPatternKeyRepr::Sequence(_) => None,
        }
    }
}

/// Largest window for which NumPy's default argsort matches stable tie order.
const NUMPY_DEFAULT_ARGSORT_STABLE_LIMIT: usize = 16;

/// Argsort using NumPy default tie semantics where parity is guaranteed.
///
/// NumPy's default quicksort produces the same permutation as a stable sort
/// for windows up to 16 elements. For longer windows with ties NumPy's
/// unstable tie order is not reproduced, so the Rust unstable sort is used and
/// exact parity is not guaranteed. Single-window simple symbolization ignores
/// the `stable` flag and always uses this helper, so the >= 17 tie limitation
/// applies to both stability settings on that path. Generic symbolization
/// uses a stable sort when requested for deterministic tie parity at any
/// supported order.
fn argsort_numpy_default(window: &[f64], idx: &mut [usize]) {
    argsort(
        window,
        idx,
        window.len() <= NUMPY_DEFAULT_ARGSORT_STABLE_LIMIT,
    );
}

/// Argsort for f64 values.
///
/// Returns indices that would sort the slice in ascending order.
/// If stable is true, ties are resolved by the original index order (stable),
/// matching numpy.argsort(stable=True).
/// If stable is false, ties are resolved arbitrarily (unstable).
pub(crate) fn argsort(window: &[f64], idx: &mut [usize], stable: bool) {
    for (i, val) in idx.iter_mut().enumerate() {
        *val = i;
    }
    if stable {
        idx.sort_by(|&i, &j| {
            let a = window[i];
            let b = window[j];
            match a.partial_cmp(&b) {
                Some(ord) => {
                    if ord == core::cmp::Ordering::Equal {
                        i.cmp(&j)
                    } else {
                        ord
                    }
                }
                None => {
                    // One or both are NaN.
                    // To be consistent, NaNs are "greater" than everything.
                    if a.is_nan() && b.is_nan() {
                        i.cmp(&j)
                    } else if a.is_nan() {
                        core::cmp::Ordering::Greater
                    } else {
                        core::cmp::Ordering::Less
                    }
                }
            }
        });
    } else {
        idx.sort_unstable_by(|&i, &j| {
            let a = window[i];
            let b = window[j];
            match a.partial_cmp(&b) {
                Some(ord) => ord,
                None => {
                    if a.is_nan() && b.is_nan() {
                        core::cmp::Ordering::Equal
                    } else if a.is_nan() {
                        core::cmp::Ordering::Greater
                    } else {
                        core::cmp::Ordering::Less
                    }
                }
            }
        });
    }
}

/// Compute the Lehmer code (factoradic ranking) for a given permutation.
///
/// The input is a permutation of 0..m-1 represented as indices in the order
/// they would appear when sorting a window. This matches the output of argsort.
///
/// Panics if m > 20 (u64 overflow risk for factorial weights).
pub fn lehmer_code(perm: &[usize]) -> u64 {
    let n = perm.len();
    if n > 20 {
        panic!("For embedding dimensions larger than 20, the integer will be too large for u64.");
    }
    // Precompute factorials up to n
    let mut fact: Vec<u128> = vec![1u128; n];
    for i in 1..n {
        fact[i] = fact[i - 1] * (i as u128);
    }

    let mut acc: u128 = 0;
    for i in 0..n {
        let mut c = 0u128;
        for j in (i + 1)..n {
            if perm[i] > perm[j] {
                c += 1;
            }
        }
        let weight = fact[n - 1 - i];
        acc += c * weight;
    }
    // Fit into u64 (guaranteed for n <= 20)
    acc as u64
}

/// Internal version of lehmer_code that avoids recomputing factorials.
pub(crate) fn lehmer_code_with_fact(perm: &[usize], fact: &[u128]) -> u64 {
    let n = perm.len();
    let mut acc: u128 = 0;
    for i in 0..n {
        let mut c = 0u128;
        for j in (i + 1)..n {
            if perm[i] > perm[j] {
                c += 1;
            }
        }
        let weight = fact[n - 1 - i];
        acc += c * weight;
    }
    acc as u64
}

/// Remap u64 codes to compact i32 IDs for use with discrete estimators.
/// Each unique u64 code gets assigned a unique i32 ID based on first occurrence order.
pub fn remap_u64_to_i32(codes: &Array1<u64>) -> Array1<i32> {
    let mut map: FxHashMap<u64, i32> =
        FxHashMap::with_capacity_and_hasher(codes.len(), Default::default());
    let mut next_id: i32 = 0;
    let mut out = Vec::with_capacity(codes.len());
    for &c in codes.iter() {
        let id = *map.entry(c).or_insert_with(|| {
            let v = next_id;
            next_id = next_id
                .checked_add(1)
                .expect("Too many unique patterns to fit into i32");
            v
        });
        out.push(id);
    }
    Array1::from(out)
}

/// Convert a time series into compact i32 ordinal pattern codes.
///
/// This is a thin wrapper around `symbolize_series_u64` that remaps the raw Lehmer codes
/// to a compact i32 index space for integration with discrete estimators.
///
/// Note: The remapping is based on first-occurrence order, so the resulting IDs
/// will NOT match raw Lehmer codes and may differ from Python's symbolization
/// values (which use raw Lehmer codes or value-sorted remapping).
///
/// - order (m) ≥ 1
/// - step_size (τ) ≥ 1
/// - Supports orders up to 20 (Lehmer code fits in u64)
///
/// For parity testing against Python, use `symbolize_series_u64` instead.
pub fn symbolize_series_compact(
    series: &Array1<f64>,
    order: usize,
    step_size: usize,
    stable: bool,
) -> Array1<i32> {
    let codes_u64 = symbolize_series_u64(series, order, step_size, stable);
    remap_u64_to_i32(&codes_u64)
}

/// Return raw Lehmer codes (u64) for permutation patterns without remapping.
/// Useful for parity tests against Python `utils.symbolize_series(to_int=True)`.
///
/// With `stable = true`, ties follow stable argsort order exactly for every
/// supported order. With `stable = false`, windows up to 16 elements use the
/// same tie order as NumPy's default argsort. For windows of 17 or more
/// elements with ties, NumPy's unstable tie order is not guaranteed to match
/// Rust's unstable sort, so exact parity is not claimed for that combination.
pub fn symbolize_series_u64(
    series: &Array1<f64>,
    order: usize,
    step_size: usize,
    stable: bool,
) -> Array1<u64> {
    if order < 1 {
        panic!("The embedding order must be a positive integer.");
    }
    if step_size < 1 {
        panic!("The step_size must be a positive integer.");
    }
    if order > 20 {
        panic!("For embedding dimensions larger than 20, the integer will be too large for u64.");
    }

    let n = series.len();
    if n == 0 {
        return Array1::<u64>::zeros(0);
    }

    let span = (order - 1) * step_size;
    if n <= span {
        return Array1::<u64>::zeros(0);
    }

    let n_windows = n - span;
    let mut out: Vec<u64> = Vec::with_capacity(n_windows);

    // Precompute factorials once for the whole series (per-window allocation avoided)
    let mut fact: Vec<u128> = vec![1u128; order];
    for i in 1..order {
        fact[i] = fact[i - 1] * (i as u128);
    }

    let series_slice = series.as_slice().unwrap();

    // Reuse buffers to avoid repeated allocations
    let mut w: Vec<f64> = vec![0.0; order];
    let mut idx: Vec<usize> = (0..order).collect();

    for t in 0..n_windows {
        for j in 0..order {
            w[j] = series_slice[t + j * step_size];
        }

        if stable {
            argsort(&w, &mut idx, true);
        } else {
            argsort_numpy_default(&w, &mut idx);
        }
        let code_u64 = lehmer_code_with_fact(&idx, &fact);
        out.push(code_u64);
    }
    Array1::from(out)
}

/// Return canonical pattern keys using Python simple ordinal entropy precedence.
///
/// The precedence matches the Python ordinal entropy estimator:
/// 1. Order 1 uses one constant key for every sample.
/// 2. An exact single window `(order - 1) * step_size + 1 == series.len()` uses
///    the raw argsort permutation of the full series, ignoring `stable`.
/// 3. Order 2 with step size 1 maps `x[t] < x[t + 1]` to `(0, 1)` and every
///    other comparison including ties to `(1, 0)`.
/// 4. Order 3 with step size 1 uses the boolean comparison mapping.
/// 5. All other cases use generic window argsort with the requested stability.
///
/// The returned keys always encode an exact permutation identity. Single-window
/// symbolization ignores `stable` and uses NumPy default argsort semantics. For
/// a single-window series of 17 or more elements with ties, NumPy's unstable
/// tie order is not guaranteed to match even when `stable = true`. Generic
/// symbolization has the same tie-order limitation only when `stable = false`.
/// Core does not claim parity for those high-order tie cases.
pub(crate) fn symbolize_series_simple_keys(
    series: &Array1<f64>,
    order: usize,
    step_size: usize,
    stable: bool,
) -> Vec<OrdinalPatternKey> {
    if order < 1 {
        panic!("The embedding order must be a positive integer.");
    }
    if step_size < 1 {
        panic!("The step_size must be a positive integer.");
    }
    if order > 20 {
        panic!("For embedding dimensions larger than 20, the integer will be too large for u64.");
    }

    let n = series.len();
    if n == 0 {
        return Vec::new();
    }

    let span = (order - 1) * step_size;
    if n <= span {
        return Vec::new();
    }

    let series_slice = series.as_slice().unwrap();

    if order == 1 {
        return vec![OrdinalPatternKey::from_lehmer(1, 0); n];
    }

    if n == span + 1 {
        let mut idx: Vec<usize> = (0..n).collect();
        argsort_numpy_default(series_slice, &mut idx);
        return vec![OrdinalPatternKey::from_permutation(&idx)];
    }

    if order == 2 && step_size == 1 {
        return (0..n - 1)
            .map(|t| {
                let code = if series_slice[t] < series_slice[t + 1] {
                    0
                } else {
                    1
                };
                OrdinalPatternKey::from_lehmer(2, code)
            })
            .collect();
    }

    if order == 3 && step_size == 1 {
        return (0..n - 2)
            .map(|t| {
                let x0 = series_slice[t];
                let x1 = series_slice[t + 1];
                let x2 = series_slice[t + 2];
                let gt1 = x0 < x1;
                let gt2 = x1 < x2;
                let gt3 = x0 < x2;
                let perm: [usize; 3] = match (gt1, gt2, gt3) {
                    (true, true, true) => [0, 1, 2],
                    (true, false, true) => [0, 2, 1],
                    (false, true, true) => [1, 0, 2],
                    (true, false, false) => [1, 2, 0],
                    (false, true, false) => [2, 0, 1],
                    (false, false, false) => [2, 1, 0],
                    _other => {
                        let w = [x0, x1, x2];
                        let mut idx = [0usize, 1usize, 2usize];
                        argsort(&w, &mut idx, true);
                        idx
                    }
                };
                OrdinalPatternKey::from_lehmer(3, lehmer_code(&perm))
            })
            .collect();
    }

    let n_windows = n - span;
    let mut out = Vec::with_capacity(n_windows);
    let mut fact: Vec<u128> = vec![1u128; order];
    for i in 1..order {
        fact[i] = fact[i - 1] * (i as u128);
    }
    let mut w: Vec<f64> = vec![0.0; order];
    let mut idx: Vec<usize> = (0..order).collect();

    for t in 0..n_windows {
        for j in 0..order {
            w[j] = series_slice[t + j * step_size];
        }
        if stable {
            argsort(&w, &mut idx, true);
        } else {
            argsort_numpy_default(&w, &mut idx);
        }
        let code = lehmer_code_with_fact(&idx, &fact);
        out.push(OrdinalPatternKey::from_lehmer(order, code));
    }
    out
}

/// Return compact `i32` labels using Python simple ordinal entropy precedence.
///
/// This is the allocation-light entropy path. It follows the same precedence
/// and tie policy as [`symbolize_series_simple_keys`] but skips canonical key
/// construction, which is only needed lazily for PMF and JSD access. Labels are
/// raw Lehmer codes for pattern lengths up to 12 and first-occurrence compact
/// labels for longer patterns. The single-window case uses one arbitrary label
/// because its distribution and local values depend only on having one window.
pub(crate) fn symbolize_series_simple_codes(
    series: &Array1<f64>,
    order: usize,
    step_size: usize,
    stable: bool,
) -> Array1<i32> {
    if order < 1 {
        panic!("The embedding order must be a positive integer.");
    }
    if step_size < 1 {
        panic!("The step_size must be a positive integer.");
    }
    if order > 20 {
        panic!("For embedding dimensions larger than 20, the integer will be too large for u64.");
    }

    let n = series.len();
    if n == 0 {
        return Array1::zeros(0);
    }

    let span = (order - 1) * step_size;
    if n <= span {
        return Array1::zeros(0);
    }

    let series_slice = series.as_slice().unwrap();

    if order == 1 {
        return Array1::from_elem(n, 0);
    }

    if n == span + 1 {
        return Array1::from_elem(1, 0);
    }

    if order == 2 && step_size == 1 {
        let mut out = Vec::with_capacity(n - 1);
        for t in 0..n - 1 {
            out.push(if series_slice[t] < series_slice[t + 1] {
                0
            } else {
                1
            });
        }
        return Array1::from(out);
    }

    if order == 3 && step_size == 1 {
        let mut out = Vec::with_capacity(n - 2);
        for t in 0..n - 2 {
            let x0 = series_slice[t];
            let x1 = series_slice[t + 1];
            let x2 = series_slice[t + 2];
            let code = match (x0 < x1, x1 < x2, x0 < x2) {
                (true, true, true) => 0,
                (true, false, true) => 1,
                (false, true, true) => 2,
                (true, false, false) => 3,
                (false, true, false) => 4,
                (false, false, false) => 5,
                _other => {
                    let w = [x0, x1, x2];
                    let mut idx = [0usize, 1usize, 2usize];
                    argsort(&w, &mut idx, true);
                    lehmer_code(&idx) as i32
                }
            };
            out.push(code);
        }
        return Array1::from(out);
    }

    let n_windows = n - span;
    let mut out = Vec::with_capacity(n_windows);
    let mut fact: Vec<u128> = vec![1u128; order];
    for i in 1..order {
        fact[i] = fact[i - 1] * (i as u128);
    }
    let mut w: Vec<f64> = vec![0.0; order];
    let mut idx: Vec<usize> = (0..order).collect();
    let use_raw = order <= 12;
    let mut compact: Option<FxHashMap<u64, i32>> = None;
    let mut next_id = 0i32;

    for t in 0..n_windows {
        for j in 0..order {
            w[j] = series_slice[t + j * step_size];
        }
        if stable {
            argsort(&w, &mut idx, true);
        } else {
            argsort_numpy_default(&w, &mut idx);
        }
        let code = lehmer_code_with_fact(&idx, &fact);
        if use_raw {
            out.push(code as i32);
        } else {
            let map = compact.get_or_insert_with(FxHashMap::default);
            let label = if let Some(&label) = map.get(&code) {
                label
            } else {
                let label = next_id;
                next_id = next_id
                    .checked_add(1)
                    .expect("Too many unique patterns to fit into i32");
                map.insert(code, label);
                label
            };
            out.push(label);
        }
    }
    Array1::from(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_argsort_basic() {
        let window = [3.0, 1.0, 4.0, 2.0];
        let mut idx = [0usize; 4];
        argsort(&window, &mut idx, true);
        assert_eq!(idx, [1, 3, 0, 2]);

        argsort(&window, &mut idx, false);
        assert_eq!(idx, [1, 3, 0, 2]);
    }

    #[test]
    fn test_argsort_stable_with_ties() {
        let window = [1.0, 2.0, 1.0, 0.0];
        let mut idx = [0usize; 4];
        // Indices of 1.0 are 0 and 2.
        // Stable sort should keep them as 0 then 2.
        argsort(&window, &mut idx, true);
        assert_eq!(idx, [3, 0, 2, 1]);
    }

    #[test]
    fn test_argsort_unstable_with_ties() {
        let window = [1.0, 2.0, 1.0, 0.0];
        let mut idx = [0usize; 4];
        // Unstable sort doesn't guarantee order of ties.
        argsort(&window, &mut idx, false);

        // Verify that it is a valid sort
        for i in 0..3 {
            assert!(window[idx[i]] <= window[idx[i + 1]]);
        }

        // In this specific case, 0.0 is at index 3, 2.0 is at index 1.
        assert_eq!(idx[0], 3);
        assert_eq!(idx[3], 1);
        // idx[1] and idx[2] must be 0 and 2 in some order.
        assert!((idx[1] == 0 && idx[2] == 2) || (idx[1] == 2 && idx[2] == 0));
    }

    #[test]
    fn test_argsort_empty() {
        let window: [f64; 0] = [];
        let mut idx: [usize; 0] = [];
        argsort(&window, &mut idx, true);
        // Should not panic
    }

    #[test]
    fn test_argsort_single_element() {
        let window = [42.0];
        let mut idx = [0usize];
        argsort(&window, &mut idx, true);
        assert_eq!(idx, [0]);
    }

    #[test]
    fn test_argsort_nan() {
        let window = [1.0, f64::NAN, 0.0];
        let mut idx = [0usize; 3];
        // Our implementation treats NaN as "Greater" than everything.

        // Stable:
        argsort(&window, &mut idx, true);
        // 0.0 (idx 2) < 1.0 (idx 0) < NaN (idx 1)
        assert_eq!(idx, [2, 0, 1]);

        // Unstable:
        argsort(&window, &mut idx, false);
        assert_eq!(idx, [2, 0, 1]);
    }

    #[test]
    fn test_remap_u64_to_i32_parametrized() {
        use ndarray::array;

        let test_cases: [(&str, Array1<u64>, Array1<i32>); 6] = [
            (
                "basic",
                array![100, 200, 100, 300, 200, 400],
                array![0, 1, 0, 2, 1, 3],
            ),
            ("empty", Array1::<u64>::zeros(0), Array1::<i32>::zeros(0)),
            (
                "all_same",
                Array1::from_elem(5, 42u64),
                Array1::from_elem(5, 0i32),
            ),
            (
                "all_unique",
                array![10, 20, 30, 40, 50],
                array![0, 1, 2, 3, 4],
            ),
            (
                "first_occurrence_order",
                array![50, 10, 50, 30, 10, 30],
                array![0, 1, 0, 2, 1, 2],
            ),
            (
                "large_values",
                array![u64::MAX, u64::MIN, u64::MAX, 1234567890123456789u64],
                array![0, 1, 0, 2],
            ),
        ];

        for (name, input, expected) in test_cases.iter() {
            assert_eq!(
                remap_u64_to_i32(input),
                *expected,
                "test case {name:?} failed"
            );
        }
    }

    #[test]
    fn test_symbolize_series_u64_basic() {
        use ndarray::array;

        let series = array![1.0, 2.0, 3.0, 2.0, 1.0];

        // Order 1 - each point is independent
        let result = symbolize_series_u64(&series, 1, 1, true);
        assert_eq!(result.len(), 5);

        // Order 2 - pattern size 2
        let result = symbolize_series_u64(&series, 2, 1, true);
        assert_eq!(result.len(), 4); // 5 - (2-1)*1

        // Order 3 - pattern size 3
        let result = symbolize_series_u64(&series, 3, 1, true);
        assert_eq!(result.len(), 3); // 5 - (3-1)*1
    }

    #[test]
    fn test_symbolize_series_u64_empty() {
        use ndarray::array;

        let series = array![];
        let result = symbolize_series_u64(&series, 2, 1, true);
        assert_eq!(result.len(), 0);
    }

    #[test]
    #[should_panic(expected = "The embedding order must be a positive integer.")]
    fn test_symbolize_series_u64_invalid_order() {
        use ndarray::array;

        let series = array![1.0, 2.0, 3.0];
        symbolize_series_u64(&series, 0, 1, true);
    }

    #[test]
    #[should_panic(expected = "The step_size must be a positive integer.")]
    fn test_symbolize_series_u64_invalid_step() {
        use ndarray::array;

        let series = array![1.0, 2.0, 3.0];
        symbolize_series_u64(&series, 2, 0, true);
    }

    fn simple_codes(series: &Array1<f64>, order: usize, step: usize, stable: bool) -> Vec<u64> {
        symbolize_series_simple_keys(series, order, step, stable)
            .into_iter()
            .map(|key| key.lehmer_code().expect("expected compact Lehmer key"))
            .collect()
    }

    #[test]
    fn test_simple_order_two_tie_and_descending_mapping() {
        use ndarray::array;

        let series = array![1.0, 1.0, 2.0, 1.0, 2.0];
        // Pairs are tie, ascending, descending, ascending.
        // Python maps ascending to (0, 1) and ties/descending to (1, 0).
        assert_eq!(simple_codes(&series, 2, 1, true), vec![1, 0, 1, 0]);
        assert_eq!(simple_codes(&series, 2, 1, false), vec![1, 0, 1, 0]);

        let descending = array![4.0, 3.0, 2.0, 1.0];
        assert_eq!(simple_codes(&descending, 2, 1, true), vec![1, 1, 1]);
    }

    #[test]
    fn test_simple_single_window_precedence_order_two_tie() {
        use ndarray::array;

        // n = 2 is an exact single window, so raw argsort runs before the
        // order-2 comparison fast path. A tie keeps argsort order (0, 1).
        let tie = array![1.0, 1.0];
        assert_eq!(simple_codes(&tie, 2, 1, true), vec![0]);
        assert_eq!(simple_codes(&tie, 2, 1, false), vec![0]);

        let descending = array![2.0, 1.0];
        assert_eq!(simple_codes(&descending, 2, 1, true), vec![1]);
    }

    #[test]
    fn test_simple_single_window_precedence_order_three_tie() {
        use ndarray::array;

        // Raw argsort of [1, 2, 2] is (0, 1, 2), while the order-3 boolean
        // mapping would produce (0, 2, 1). Single-window precedence wins.
        let tie = array![1.0, 2.0, 2.0];
        assert_eq!(simple_codes(&tie, 3, 1, true), vec![0]);

        let fast_path = array![1.0, 2.0, 2.0, 3.0];
        assert_eq!(simple_codes(&fast_path, 3, 1, true), vec![1, 2]);
    }

    #[test]
    fn test_simple_order_three_boolean_mapping() {
        use ndarray::array;

        let series = array![1.0, 2.0, 3.0, 2.0, 1.0];
        assert_eq!(simple_codes(&series, 3, 1, true), vec![0, 3, 5]);
    }

    #[test]
    fn test_simple_single_window_uses_full_series_argsort_key() {
        use ndarray::array;

        let ascending = array![1.0, 2.0, 3.0];
        let swapped = array![2.0, 1.0, 3.0];
        let keys_a = symbolize_series_simple_keys(&ascending, 2, 2, true);
        let keys_b = symbolize_series_simple_keys(&swapped, 2, 2, true);
        assert_eq!(keys_a.len(), 1);
        assert_eq!(keys_b.len(), 1);
        assert_eq!(keys_a[0].len(), 3);
        assert_eq!(keys_a[0].lehmer_code(), Some(0));
        assert_eq!(keys_b[0].lehmer_code(), Some(2));
        assert_ne!(keys_a[0], keys_b[0]);
    }

    #[test]
    fn test_simple_order_one_uses_constant_key() {
        use ndarray::array;

        let series = array![3.0, 1.0, 4.0, 2.0];
        let keys = symbolize_series_simple_keys(&series, 1, 1, true);
        assert_eq!(keys.len(), series.len());
        assert!(keys.iter().all(|key| key.len() == 1));
        assert!(keys.iter().all(|key| key.lehmer_code() == Some(0)));
    }

    #[test]
    fn test_simple_long_single_window_uses_exact_sequence_key() {
        let ascending = Array1::from_iter((0..22).map(|i| i as f64));
        let descending = Array1::from_iter((0..22).map(|i| (21 - i) as f64));
        let key_a = symbolize_series_simple_keys(&ascending, 2, 21, true);
        let key_b = symbolize_series_simple_keys(&descending, 2, 21, true);
        assert_eq!(key_a.len(), 1);
        assert_eq!(key_b.len(), 1);
        assert_eq!(key_a[0].len(), 22);
        assert_eq!(key_a[0].lehmer_code(), None);
        assert_ne!(key_a[0], key_b[0]);

        let scaled = Array1::from_iter((0..22).map(|i| (i as f64) * 3.0 + 5.0));
        let key_c = symbolize_series_simple_keys(&scaled, 2, 21, true);
        assert_eq!(key_a[0], key_c[0]);
    }

    #[test]
    #[should_panic(expected = "For embedding dimensions larger than 20")]
    fn test_simple_order_limit_panics() {
        use ndarray::array;

        let series = array![1.0, 2.0, 3.0, 4.0];
        let _ = symbolize_series_simple_keys(&series, 21, 1, true);
    }

    #[test]
    fn test_symbolize_series_u64_unstable_small_ties_match_stable() {
        use ndarray::array;

        let series = array![1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0];
        for order in [2usize, 3, 4, 5] {
            let stable = symbolize_series_u64(&series, order, 1, true);
            let default = symbolize_series_u64(&series, order, 1, false);
            assert_eq!(stable, default, "tie mismatch for order {order}");
        }
    }

    #[test]
    fn test_ordinal_pattern_key_lengths_do_not_merge() {
        let length_one = OrdinalPatternKey::from_lehmer(1, 0);
        let length_two = OrdinalPatternKey::from_lehmer(2, 0);
        assert_ne!(length_one, length_two);
        assert_eq!(length_one.len(), 1);
        assert!(!length_one.is_empty());
    }

    #[test]
    fn test_simple_codes_follow_simple_key_precedence() {
        use ndarray::array;

        let one = array![3.0, 1.0, 4.0];
        assert_eq!(
            symbolize_series_simple_codes(&one, 1, 1, true),
            array![0, 0, 0]
        );

        let two = array![1.0, 1.0, 2.0, 1.0, 2.0];
        assert_eq!(
            symbolize_series_simple_codes(&two, 2, 1, true),
            array![1, 0, 1, 0]
        );

        let single_tie = array![1.0, 1.0];
        assert_eq!(
            symbolize_series_simple_codes(&single_tie, 2, 1, true),
            array![0]
        );

        let single_three_tie = array![1.0, 2.0, 2.0];
        assert_eq!(
            symbolize_series_simple_codes(&single_three_tie, 3, 1, true),
            array![0]
        );

        let three_fast = array![1.0, 2.0, 2.0, 3.0];
        assert_eq!(
            symbolize_series_simple_codes(&three_fast, 3, 1, true),
            array![1, 2]
        );
    }
}
