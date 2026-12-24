// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2, ArrayView1, Axis};
use rustc_hash::FxHashMap;

/// Shared dataset and utilities for discrete (histogram-based) entropy estimators.
pub struct DiscreteDataset {
    /// Original integer data (1D). Empty when built from a borrowed slice
    /// (see [`DiscreteDataset::from_borrowed`]).
    pub data: Array1<i32>,
    /// Counts per unique symbol
    pub counts: FxHashMap<i32, usize>,
    /// Total number of observations
    pub n: usize,
    /// Number of unique symbols
    pub k: usize,
    /// Probability dictionary p(x) for each unique symbol
    pub dist: FxHashMap<i32, f64>,
    /// Whether `data` holds the observations (local values available). False
    /// for the borrowed, global-value-only constructor.
    pub has_data: bool,
    /// Global entropy (nats), precomputed when the borrowed constructor used a
    /// dense histogram. `counts`/`dist` are then empty.
    pub entropy: Option<f64>,
    /// Dense histogram `(min, counts)` behind [`Self::entropy`], kept only for the
    /// rare cross-entropy lookup on a borrowed dataset.
    pub dense: Option<(i32, Vec<u32>)>,
}

impl DiscreteDataset {
    /// Build a DiscreteDataset from raw 1D integer data
    pub fn from_data(data: Array1<i32>) -> Self {
        let n = data.len();
        let counts = count_frequencies(&data);
        let k = counts.len();
        let n_f = n as f64;
        let mut dist = FxHashMap::with_capacity_and_hasher(k, Default::default());
        for (val, cnt) in counts.iter() {
            dist.insert(*val, *cnt as f64 / n_f);
        }
        Self {
            data,
            counts,
            n,
            k,
            dist,
            has_data: true,
            entropy: None,
            dense: None,
        }
    }

    /// Build a DiscreteDataset from precomputed counts (e.g. GPU histogram) and original data.
    pub fn from_counts_and_data(data: Array1<i32>, counts: FxHashMap<i32, usize>) -> Self {
        let n = data.len();
        let k = counts.len();
        let n_f = n as f64;
        let mut dist = FxHashMap::with_capacity_and_hasher(k, Default::default());
        for (val, cnt) in counts.iter() {
            dist.insert(*val, *cnt as f64 / n_f);
        }
        Self {
            data,
            counts,
            n,
            k,
            dist,
            has_data: true,
            entropy: None,
            dense: None,
        }
    }

    /// Build a global-value-only dataset from a **borrowed** slice, computing
    /// the frequency counts without taking ownership of the observations.
    ///
    /// `data` is left empty and `has_data` is false, so [`map_probs`] and the
    /// local-value paths are unavailable; this exists so a caller that already
    /// owns the input can `Entropy::new_discrete_from_slice(...)` a pre-loaded
    /// column without an N-copy per call.
    ///
    /// When the values form a small non-negative range the counts are kept as a
    /// dense histogram and the entropy is computed here, avoiding the hash map
    /// (this path is what the discrete benchmarks time). `counts`/`dist` are
    /// then empty; [`Self::prob_map`] materialises them if needed.
    ///
    /// [`map_probs`]: Self::map_probs
    pub fn from_borrowed(data: &[i32]) -> Self {
        let n = data.len();
        if let Some((min_v, dense)) = dense_histogram(data) {
            let n_f = n as f64;
            let mut h = 0.0_f64;
            let mut k = 0usize;
            for &c in &dense {
                if c != 0 {
                    k += 1;
                    let p = c as f64 / n_f;
                    h -= p * p.ln();
                }
            }
            return Self {
                data: Array1::zeros(0),
                counts: FxHashMap::default(),
                n,
                k,
                dist: FxHashMap::default(),
                has_data: false,
                entropy: Some(h),
                dense: Some((min_v, dense)),
            };
        }
        let counts = count_frequencies_slice(data);
        let k = counts.len();
        let n_f = n as f64;
        let mut dist = FxHashMap::with_capacity_and_hasher(k, Default::default());
        for (val, cnt) in counts.iter() {
            dist.insert(*val, *cnt as f64 / n_f);
        }
        Self {
            data: Array1::zeros(0),
            counts,
            n,
            k,
            dist,
            has_data: false,
            entropy: None,
            dense: None,
        }
    }

    /// Build a global-value-only dataset from a **borrowed** slice, retaining
    /// only the support counts and probabilities (no owned copy of the raw
    /// observations). Used by estimators whose formula needs counts or
    /// probabilities rather than only the precomputed MLE entropy.
    ///
    /// `data` is left empty and `has_data` is false, so local values are
    /// unavailable. As in [`Self::from_borrowed`], counts are computed in one
    /// pass over the borrowed slice.
    pub(crate) fn from_borrowed_histogram(data: &[i32]) -> Self {
        Self::borrowed_histogram(data, true)
    }

    /// Like [`Self::from_borrowed_histogram`], but omits the probability map
    /// for estimators whose formulas only read counts.
    pub(crate) fn from_borrowed_histogram_without_dist(data: &[i32]) -> Self {
        Self::borrowed_histogram(data, false)
    }

    fn borrowed_histogram(data: &[i32], include_dist: bool) -> Self {
        let n = data.len();
        Self::from_counts_only(count_frequencies_slice(data), n, include_dist)
    }

    /// Like [`Self::from_borrowed_histogram`] with a known alphabet
    /// (`0..alphabet`): counts into a dense histogram in one pass and falls
    /// back to the general borrowed histogram if any value lies outside
    /// `0..alphabet` or the declared alphabet is implausibly large for the
    /// input (guarded before any allocation).
    pub(crate) fn from_borrowed_histogram_with_alphabet(data: &[i32], alphabet: usize) -> Self {
        Self::borrowed_histogram_with_alphabet_impl(data, alphabet, true)
    }

    /// Like [`Self::from_borrowed_histogram_with_alphabet`], without the
    /// probability map for estimators that only read counts.
    pub(crate) fn from_borrowed_histogram_with_alphabet_without_dist(
        data: &[i32],
        alphabet: usize,
    ) -> Self {
        Self::borrowed_histogram_with_alphabet_impl(data, alphabet, false)
    }

    fn borrowed_histogram_with_alphabet_impl(
        data: &[i32],
        alphabet: usize,
        include_dist: bool,
    ) -> Self {
        let n = data.len();
        if !dense_alphabet_within_limit(alphabet, n) {
            return Self::borrowed_histogram(data, include_dist);
        }
        let mut dense = vec![0usize; alphabet];
        for &v in data {
            // A negative code wraps to an index far above the table cap on
            // cast and misses `get_mut`, so no separate sign check is needed.
            match dense.get_mut(v as usize) {
                Some(c) => *c += 1,
                None => return Self::borrowed_histogram(data, include_dist),
            }
        }
        let nonzero = dense.iter().filter(|&&cnt| cnt != 0).count();
        let mut counts = FxHashMap::with_capacity_and_hasher(nonzero, Default::default());
        for (i, &cnt) in dense.iter().enumerate() {
            if cnt != 0 {
                counts.insert(i as i32, cnt);
            }
        }
        Self::from_counts_only(counts, n, include_dist)
    }

    /// Build a global-value-only dataset from validated support labels and
    /// positive counts. No raw observations are retained (`has_data` is false).
    pub(crate) fn from_labeled_counts(labels: &[i32], counts: &[usize], n: usize) -> Self {
        Self::labeled_counts(labels, counts, n, true)
    }

    /// Like [`Self::from_labeled_counts`], without the probability map for
    /// estimators that only read counts.
    pub(crate) fn from_labeled_counts_without_dist(
        labels: &[i32],
        counts: &[usize],
        n: usize,
    ) -> Self {
        Self::labeled_counts(labels, counts, n, false)
    }

    fn labeled_counts(labels: &[i32], counts: &[usize], n: usize, include_dist: bool) -> Self {
        let k = labels.len();
        let n_f = n as f64;
        let mut count_map = FxHashMap::with_capacity_and_hasher(k, Default::default());
        let mut dist = if include_dist {
            FxHashMap::with_capacity_and_hasher(k, Default::default())
        } else {
            FxHashMap::default()
        };
        for (&label, &cnt) in labels.iter().zip(counts.iter()) {
            debug_assert_ne!(cnt, 0, "validated counts are positive");
            count_map.insert(label, cnt);
            if include_dist {
                dist.insert(label, cnt as f64 / n_f);
            }
        }
        Self {
            data: Array1::zeros(0),
            counts: count_map,
            n,
            k,
            dist,
            has_data: false,
            entropy: None,
            dense: None,
        }
    }

    fn from_counts_only(counts: FxHashMap<i32, usize>, n: usize, include_dist: bool) -> Self {
        let k = counts.len();
        let n_f = n as f64;
        let mut dist = if include_dist {
            FxHashMap::with_capacity_and_hasher(k, Default::default())
        } else {
            FxHashMap::default()
        };
        if include_dist {
            for (val, cnt) in counts.iter() {
                dist.insert(*val, *cnt as f64 / n_f);
            }
        }
        Self {
            data: Array1::zeros(0),
            counts,
            n,
            k,
            dist,
            has_data: false,
            entropy: None,
            dense: None,
        }
    }

    /// Panic with an explanatory message when a direct `local_values()` call is
    /// made on a borrowed/counts dataset that retains no per-sample sequence.
    pub(crate) fn require_local_data(&self, estimator: &str) {
        if !self.has_data {
            panic!(
                "local values are unavailable for {estimator} built from a borrowed slice or precomputed counts; use owned data or OptionalLocalValues::local_values_opt()"
            );
        }
    }

    /// Map each sample to its probability using the cached distribution dictionary
    pub fn map_probs(&self) -> Array1<f64> {
        if !self.has_data {
            return Array1::zeros(0);
        }
        self.data.mapv(|v| self.dist[&v])
    }

    /// Borrowed, global-value-only variant with a **known alphabet** (`0..alphabet`):
    /// counts into a dense histogram of size `alphabet` in a **single pass** (no
    /// min/max scan), and the entropy is computed eagerly. Falls back to
    /// [`Self::from_borrowed`] if a value lies outside `0..alphabet` or the
    /// declared alphabet is implausibly large for the input (guarded before any
    /// allocation).
    ///
    /// Codes must be 0-based; this is the fast path the discrete benchmarks use.
    pub fn from_borrowed_with_alphabet(data: &[i32], alphabet: usize) -> Self {
        let n = data.len();
        if !dense_alphabet_within_limit(alphabet, n) {
            return Self::from_borrowed(data);
        }
        let mut counts = vec![0u32; alphabet];
        for &v in data {
            // A negative code wraps to an index far above the table cap on
            // cast and misses `get_mut`, so no separate sign check is needed.
            match counts.get_mut(v as usize) {
                Some(c) => *c += 1,
                // Out-of-alphabet value.
                None => return Self::from_borrowed(data),
            }
        }
        let n_f = n as f64;
        let mut h = 0.0_f64;
        let mut k = 0usize;
        for &c in &counts {
            if c != 0 {
                k += 1;
                let p = c as f64 / n_f;
                h -= p * p.ln();
            }
        }
        Self {
            data: Array1::zeros(0),
            counts: FxHashMap::default(),
            n,
            k,
            dist: FxHashMap::default(),
            has_data: false,
            entropy: Some(h),
            dense: Some((0, counts)),
        }
    }

    /// Probability look-up for cross-entropy, materialising it from the dense
    /// histogram when the borrowed constructor skipped the maps.
    pub fn prob_map(&self) -> FxHashMap<i32, f64> {
        if let Some((min_v, dense)) = &self.dense {
            let n_f = self.n as f64;
            return dense
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c != 0)
                .map(|(i, &c)| (min_v + i as i32, c as f64 / n_f))
                .collect();
        }
        self.dist.clone()
    }
}

/// Largest dense alphabet table we allocate for the declared-alphabet borrowed
/// constructors. Larger caller-supplied alphabets fall back to the general
/// borrowed histogram path instead of attempting a huge allocation.
const MAX_DENSE_ALPHABET: usize = 1 << 20;

/// Whether a declared alphabet is safe to materialise densely for `n` samples:
/// reject empty alphabets and implausibly large tables (both an absolute cap
/// and a size relative to the input).
fn dense_alphabet_within_limit(alphabet: usize, n: usize) -> bool {
    if alphabet == 0 || n == 0 {
        return false;
    }
    let relative_cap = n.saturating_mul(16).max(4096);
    alphabet <= MAX_DENSE_ALPHABET && alphabet <= relative_cap
}

/// Validate every column against a declared 0-based alphabet (`0..alphabet`).
/// Callers only use this after the dense-plan table caps have bounded the
/// alphabet, so negative codes wrap to large unsigned values and fail the
/// range check. Marked `#[inline(never)]` to keep plan construction compact.
#[inline(never)]
pub(crate) fn validate_declared_alphabet(cols: &[&[i32]], alphabet: usize) -> bool {
    let Ok(k) = u32::try_from(alphabet) else {
        return false;
    };
    if k == 0 {
        return false;
    }
    cols.iter().all(|col| all_codes_in_range(col, k))
}

/// Check one column against `0..k` for a bounded positive alphabet.
///
/// On x86_64 this uses baseline SSE2 directly: XOR with the sign bit maps the
/// unsigned range check to a signed comparison, so the hot loop is one load,
/// XOR, compare and OR per four samples and LLVM unrolls it further.
#[cfg(target_arch = "x86_64")]
#[inline]
fn all_codes_in_range(data: &[i32], k: u32) -> bool {
    use std::arch::x86_64::*;

    // SAFETY: x86_64 guarantees SSE2, and each chunk of 8 has two valid
    // unaligned 128-bit loads. The final scalar check covers the tail.
    unsafe {
        let bias = _mm_set1_epi32(i32::MIN);
        let limit = _mm_set1_epi32(((k ^ 0x8000_0000).wrapping_sub(1)) as i32);
        let mut bad = _mm_setzero_si128();
        let mut chunks = data.chunks_exact(8);
        for chunk in &mut chunks {
            let v0 = _mm_loadu_si128(chunk.as_ptr() as *const __m128i);
            let v1 = _mm_loadu_si128(chunk.as_ptr().add(4) as *const __m128i);
            let b0 = _mm_xor_si128(v0, bias);
            let b1 = _mm_xor_si128(v1, bias);
            // A biased value greater than `limit` corresponds to an unsigned
            // code `>= k`, including negative `i32` cast to a large `u32`.
            let i0 = _mm_cmpgt_epi32(b0, limit);
            let i1 = _mm_cmpgt_epi32(b1, limit);
            bad = _mm_or_si128(bad, _mm_or_si128(i0, i1));
        }
        if _mm_movemask_ps(_mm_castsi128_ps(bad)) != 0 {
            return false;
        }
        chunks.remainder().iter().all(|&v| (v as u32) < k)
    }
}

/// Portable fallback: one unsigned max reduction, which auto-vectorises on
/// AArch64 and other targets.
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn all_codes_in_range(data: &[i32], k: u32) -> bool {
    let mut max_code = 0u32;
    for &v in data {
        max_code = max_code.max(v as u32);
    }
    max_code < k
}

/// Build a dense histogram `(min_value, counts)` for a non-negative value range
/// small enough to be cheaper than a hash map; `None` otherwise.
fn dense_histogram(data: &[i32]) -> Option<(i32, Vec<u32>)> {
    if data.is_empty() {
        return None;
    }
    let mut min_v = i32::MAX;
    let mut max_v = i32::MIN;
    for &v in data {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    if min_v < 0 {
        return None;
    }
    let range = (max_v - min_v) as usize + 1;
    // 1-D histogram: a large alphabet is still cheap, but avoid an absurd
    // allocation for sparse, wide-range data.
    const MAX_DENSE_RANGE: usize = 1 << 20;
    if range > MAX_DENSE_RANGE {
        return None;
    }
    let mut counts = vec![0u32; range];
    for &v in data {
        counts[(v - min_v) as usize] += 1;
    }
    Some((min_v, counts))
}

/// Helper function to count the occurrences of each value in an array.
/// Uses a dense vector for small non-negative ranges, otherwise falls back to HashMap.
pub fn count_frequencies(data: &Array1<i32>) -> FxHashMap<i32, usize> {
    count_frequencies_slice(
        data.as_slice()
            .expect("ndarray Array1 should be contiguous"),
    )
}

/// Count frequencies from a raw slice of i32 values with an optimised dense mode.
pub fn count_frequencies_slice(data: &[i32]) -> FxHashMap<i32, usize> {
    let n = data.len();
    if n == 0 {
        return FxHashMap::default();
    }

    // Determine min and max to decide whether to use dense counting.
    let mut min_v = i32::MAX;
    let mut max_v = i32::MIN;
    for &v in data.iter() {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }

    // Heuristic threshold: use dense mode if values are non-negative and range is small.
    // Range limit chosen to balance memory and speed; can be tuned.
    const MAX_DENSE_RANGE: i32 = 4096;
    if min_v >= 0 {
        let range = max_v - min_v; // since min_v>=0, this won't underflow
        if range <= MAX_DENSE_RANGE {
            let len = (range as usize) + 1;
            let mut dense = vec![0usize; len];
            for &v in data.iter() {
                let idx = (v - min_v) as usize;
                dense[idx] += 1;
            }
            let mut map = FxHashMap::with_capacity_and_hasher(len, Default::default());
            for (i, &cnt) in dense.iter().enumerate() {
                if cnt != 0 {
                    map.insert(min_v + (i as i32), cnt);
                }
            }
            return map;
        }
    }

    // Fallback: generic HashMap counting
    let mut frequency_map = FxHashMap::default();
    for &value in data.iter() {
        *frequency_map.entry(value).or_insert(0) += 1;
    }
    frequency_map
}

/// Split a 2D array into a Vec of owned 1D rows for batch processing.
pub fn rows_as_vec(data: Array2<i32>) -> Vec<Array1<i32>> {
    data.axis_iter(Axis(0)).map(|row| row.to_owned()).collect()
}

/// Pack a joint tuple of `codes` (shifted by `min_code` so they are non-negative) into a
/// single `u128` key, giving each dimension a fixed `bits`-wide field. Returns `None` if any
/// shifted code does not fit in `bits` bits (caller should fall back to a `Vec` key).
fn pack_joint_key(codes: impl IntoIterator<Item = i32>, min_code: i32, bits: u32) -> Option<u128> {
    let mut key: u128 = 0;
    for (d, c) in codes.into_iter().enumerate() {
        let v = (c as i64 - min_code as i64) as u128;
        if v >= (1u128 << bits) {
            return None;
        }
        key |= v << (d as u32 * bits);
    }
    Some(key)
}

/// Reduce multiple code arrays (aligned by index) into a single compact joint code space.
///
/// Given k arrays of equal length containing compact i32 codes, this function produces a
/// single `Array1<i32>` where each position's tuple of codes is mapped to a unique compact i32 ID.
/// The mapping preserves first-occurrence order for determinism.
///
/// The joint tuple is packed into a single `u128` key (shifting codes to non-negative and
/// giving each dimension a fixed bit width) to avoid per-entry `Vec<i32>` allocation. If the
/// packing would overflow (`k * bit_width > 128`), a `Vec<i32>`-keyed fallback is used.
pub fn reduce_joint_space_compact(code_arrays: &[Array1<i32>]) -> Array1<i32> {
    let views: Vec<ArrayView1<i32>> = code_arrays.iter().map(|arr| arr.view()).collect();
    reduce_views_compact(&views)
}

/// Core of [`reduce_joint_space_compact`] operating on borrowed column views,
/// so callers holding strided embedding columns can reduce without
/// materialising arrays.
pub(crate) fn reduce_views_compact(cols: &[ArrayView1<i32>]) -> Array1<i32> {
    reduce_views_compact_counted(cols).0
}

/// Same reduction as [`reduce_views_compact`], additionally emitting the
/// frequency of every dense code in code order (`counts[code]`), so callers
/// can build datasets without recounting.
/// Largest dense joint table we build. Above this the joint space is too large
/// (or too sparse) for direct indexing and the packed-key hash map is used.
const DENSE_JOINT_CAP: u128 = 1 << 20;

pub(crate) fn reduce_views_compact_counted(cols: &[ArrayView1<i32>]) -> (Array1<i32>, Vec<usize>) {
    if cols.is_empty() {
        return (Array1::zeros(0), Vec::new());
    }
    let len = cols[0].len();
    for col in cols.iter() {
        assert_eq!(
            col.len(),
            len,
            "All code arrays must have the same length for joint reduction"
        );
    }
    let k = cols.len();
    if len == 0 {
        return (Array1::zeros(0), Vec::new());
    }

    // Per-column minima/ranges drive the dense mixed-radix path; the global
    // min/max is kept for the hash-map fallbacks.
    let mut mins = vec![i32::MAX; k];
    let mut maxs = vec![i32::MIN; k];
    for (d, col) in cols.iter().enumerate() {
        for &c in col.iter() {
            if c < mins[d] {
                mins[d] = c;
            }
            if c > maxs[d] {
                maxs[d] = c;
            }
        }
    }
    let min_code = *mins.iter().min().expect("non-empty");
    let max_code = *maxs.iter().max().expect("non-empty");

    let mut out: Vec<i32> = Vec::with_capacity(len);
    let mut counts: Vec<usize> = Vec::new();

    // Dense direct-index path: capacity = product of the per-column alphabet
    // sizes. Taken only when the table is small *and* not wildly sparse relative
    // to `len`; high-cardinality columns fall through to the hash map, which
    // handles huge/empty joint spaces without an allocation blowup.
    let mut capacity: u128 = 1;
    for d in 0..k {
        let range = (maxs[d] as i64 - mins[d] as i64 + 1) as u128;
        capacity = match capacity.checked_mul(range) {
            Some(c) if c <= DENSE_JOINT_CAP => c,
            _ => {
                capacity = 0;
                break;
            }
        };
    }
    if capacity > 0 && capacity <= (16 * len as u128).max(4096) {
        let cap = capacity as usize;
        let mut stride = vec![0usize; k];
        let mut acc: usize = 1;
        for d in 0..k {
            stride[d] = acc;
            acc = acc.saturating_mul((maxs[d] as i64 - mins[d] as i64 + 1) as usize);
        }
        let mut slot: Vec<i32> = vec![-1; cap];
        let mut next_id: i32 = 0;
        for (i, _) in cols[0].iter().enumerate() {
            let mut idx: usize = 0;
            for (d, col) in cols.iter().enumerate() {
                idx += (col[i] - mins[d]) as usize * stride[d];
            }
            let s = slot[idx];
            let id = if s < 0 {
                let v = next_id;
                next_id = next_id
                    .checked_add(1)
                    .expect("Too many unique joint patterns to fit into i32");
                slot[idx] = v;
                counts.push(0);
                v
            } else {
                s
            };
            counts[id as usize] += 1;
            out.push(id);
        }
        return (Array1::from(out), counts);
    }

    let range = (max_code as i64 - min_code as i64) as u128;
    let bits = (128 - range.leading_zeros()).max(1);
    if k as u128 * bits as u128 <= 128 {
        // Packed key path: each dimension occupies `bits` bits of a single u128.
        let mut map: FxHashMap<u128, i32> = FxHashMap::default();
        let mut next_id: i32 = 0;
        for i in 0..len {
            let key = pack_joint_key(cols.iter().map(|col| col[i]), min_code, bits)
                .expect("width pre-checked");
            let id = *map.entry(key).or_insert_with(|| {
                let v = next_id;
                next_id = next_id
                    .checked_add(1)
                    .expect("Too many unique joint patterns to fit into i32");
                v
            });
            if counts.len() < next_id as usize {
                counts.push(0);
            }
            counts[id as usize] += 1;
            out.push(id);
        }
    } else {
        // Fallback: keyed by the full tuple Vec (packing width too large).
        let mut map: FxHashMap<Vec<i32>, i32> = FxHashMap::default();
        let mut next_id: i32 = 0;
        for i in 0..len {
            let mut key: Vec<i32> = Vec::with_capacity(k);
            for col in cols.iter() {
                key.push(col[i]);
            }
            let id = *map.entry(key).or_insert_with(|| {
                let v = next_id;
                next_id = next_id
                    .checked_add(1)
                    .expect("Too many unique joint patterns to fit into i32");
                v
            });
            if counts.len() < next_id as usize {
                counts.push(0);
            }
            counts[id as usize] += 1;
            out.push(id);
        }
    }
    let codes = Array1::from(out);
    (codes, counts)
}
/// Reduce a 2D array (samples x dimensions) into a single compact 1D code array.
pub fn reduce_array2_compact(data: &Array2<i32>) -> Array1<i32> {
    let columns: Vec<Array1<i32>> = data.axis_iter(Axis(1)).map(|col| col.to_owned()).collect();
    reduce_joint_space_compact(&columns)
}

/// Reduce history *columns* given as (possibly strided) views into one compact
/// 1D code array. Equivalent to [`reduce_array2_compact`] over a matrix whose
/// columns are these views, without materialising that matrix.
pub(crate) fn reduce_hist_columns_compact<'a, I>(cols: I) -> Array1<i32>
where
    I: IntoIterator<Item = ndarray::ArrayView1<'a, i32>>,
{
    let views: Vec<ndarray::ArrayView1<i32>> = cols.into_iter().collect();
    reduce_views_compact(&views)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case([2, 3], 2, 3, Some(0b001_000))]
    #[case([5, 0], 0, 3, Some(0b000_101))]
    #[case([-1, 3], -1, 3, Some(0b100_000))]
    fn pack_joint_key_round_trip(
        #[case] codes: [i32; 2],
        #[case] min_code: i32,
        #[case] bits: u32,
        #[case] expected: Option<u128>,
    ) {
        assert_eq!(pack_joint_key(codes, min_code, bits), expected);
    }

    #[rstest]
    #[case([0, 4], 0, 2)]
    #[case([4, 0], 0, 2)]
    #[case([7, 0], 0, 2)]
    fn pack_joint_key_overflow_returns_none(
        #[case] codes: [i32; 2],
        #[case] min_code: i32,
        #[case] bits: u32,
    ) {
        // bits 2 can hold shifted values 0..3. codes >= 4 do not fit
        assert_eq!(pack_joint_key(codes, min_code, bits), None);
    }

    #[rstest]
    #[case(vec![-2, -2, -1], vec![3, 4, 3], vec![0, 1, 2])]
    #[case(vec![-1, -1], vec![2, 2], vec![0, 0])]
    #[case(vec![-3, -3, -3], vec![0, 1, 2], vec![0, 1, 2])]
    fn reduce_joint_space_compact_negative_codes(
        #[case] a: Vec<i32>,
        #[case] b: Vec<i32>,
        #[case] expected: Vec<i32>,
    ) {
        // Packed path must handle negative codes via the min shift.
        let result = reduce_joint_space_compact(&[Array1::from(a), Array1::from(b)]);
        assert_eq!(result, Array1::from(expected));
    }

    #[test]
    fn reduce_joint_space_compact_wide_range_falls_back() {
        // 5 dimensions spanning the full i32 range give k*bits = 5*32 > 128,
        // which forces the Vec-key fallback path.
        let a = Array1::from(vec![i32::MIN, i32::MIN, i32::MAX]);
        let b = Array1::from(vec![0, i32::MAX, 0]);
        let c = Array1::from(vec![0, 0, i32::MIN]);
        let d = Array1::from(vec![i32::MAX, 0, 0]);
        let e = Array1::from(vec![0, i32::MAX, 0]);
        let result = reduce_joint_space_compact(&[a, b, c, d, e]);
        assert_eq!(result, Array1::from(vec![0, 1, 2]));
    }

    #[test]
    fn dense_matches_hashed_joint_reduction() {
        // Small alphabets take the dense direct-index path; scaling the codes by
        // 10^6 blows the capacity guard and takes the packed-u128 hash map. Ids
        // are assigned in first-occurrence order, so both must agree exactly.
        let cols = [
            Array1::from(vec![0, 1, 0, 1, 2, 0]),
            Array1::from(vec![5, 5, 3, 5, 5, 3]),
        ];
        let scaled: Vec<Array1<i32>> = cols.iter().map(|c| c.mapv(|v| v * 1_000_000)).collect();
        let dense =
            reduce_views_compact_counted(&cols.iter().map(|c| c.view()).collect::<Vec<_>>());
        let hashed =
            reduce_views_compact_counted(&scaled.iter().map(|c| c.view()).collect::<Vec<_>>());
        assert_eq!(dense.0, hashed.0);
        assert_eq!(dense.1, hashed.1);
        assert_eq!(dense.0, Array1::from(vec![0, 1, 2, 1, 3, 2]));
        assert_eq!(dense.1, vec![1, 2, 2, 1]);
    }

    #[test]
    fn borrowed_dataset_matches_owned_counts() {
        let data = vec![0, 1, 2, 1, 0, 3, 3, 2, 1, 0];
        let owned = DiscreteDataset::from_data(Array1::from(data.clone()));
        let borrowed = DiscreteDataset::from_borrowed(&data);
        assert_eq!(owned.n, borrowed.n);
        assert_eq!(owned.k, borrowed.k);
        // The borrowed constructor may keep a dense histogram and skip the maps;
        // prob_map() materialises the same distribution either way.
        assert_eq!(owned.prob_map(), borrowed.prob_map());
        assert!(owned.has_data && !borrowed.has_data);
        assert_eq!(borrowed.map_probs().len(), 0);
        // The precomputed (dense) entropy matches the map-based value.
        if let Some(h) = borrowed.entropy {
            let n = owned.n as f64;
            let h_owned: f64 = owned
                .counts
                .values()
                .map(|&c| {
                    let p = c as f64 / n;
                    -p * p.ln()
                })
                .sum();
            assert!((h - h_owned).abs() < 1e-12, "{h} vs {h_owned}");
        }
    }

    #[rstest]
    #[case(usize::MAX)]
    #[case(1usize << 40)]
    #[case(1 << 20)]
    #[case(0)]
    fn dense_alphabet_guard_falls_back_without_large_allocation(#[case] alphabet: usize) {
        let data = vec![0, 2, 1, 2, 0];
        assert!(!dense_alphabet_within_limit(alphabet, data.len()));

        let mle = DiscreteDataset::from_borrowed_with_alphabet(&data, alphabet);
        assert_eq!(mle.n, data.len());
        assert_eq!(mle.k, 3);
        if let Some((_, dense)) = &mle.dense {
            assert!(dense.len() <= 3, "fallback allocated oversized histogram");
        }

        for ds in [
            DiscreteDataset::from_borrowed_histogram_with_alphabet(&data, alphabet),
            DiscreteDataset::from_borrowed_histogram_with_alphabet_without_dist(&data, alphabet),
        ] {
            assert_eq!(ds.n, data.len());
            assert_eq!(ds.k, 3);
            assert_eq!(ds.counts.len(), 3);
            assert!(!ds.has_data);
        }
    }

    #[rstest]
    #[case(vec![0, 2, 2, 0, 2, 0], 10)]
    #[case(vec![0, 1, 2, 1, 0], 2048)]
    fn declared_alphabet_within_limit_preserves_observed_support(
        #[case] data: Vec<i32>,
        #[case] alphabet: usize,
    ) {
        assert!(dense_alphabet_within_limit(alphabet, data.len()));
        let owned = DiscreteDataset::from_data(Array1::from(data.clone()));
        let mle = DiscreteDataset::from_borrowed_with_alphabet(&data, alphabet);
        assert_eq!(mle.k, owned.k);
        assert_eq!(mle.n, owned.n);
        let hist = DiscreteDataset::from_borrowed_histogram_with_alphabet(&data, alphabet);
        assert_eq!(hist.k, owned.k);
        assert_eq!(hist.prob_map(), owned.prob_map());
    }

    #[test]
    fn labeled_counts_can_omit_dist() {
        let labels = [-1, 4, 9];
        let counts = [2usize, 1, 3];
        let with_dist = DiscreteDataset::from_labeled_counts(&labels, &counts, 6);
        assert_eq!(with_dist.dist.len(), 3);
        assert!(!with_dist.has_data);

        let without_dist = DiscreteDataset::from_labeled_counts_without_dist(&labels, &counts, 6);
        assert!(without_dist.dist.is_empty());
        assert_eq!(without_dist.counts.len(), 3);
        assert_eq!(without_dist.n, 6);
        assert_eq!(without_dist.k, 3);
        assert!(!without_dist.has_data);
    }

    #[test]
    fn reduce_joint_space_compact_empty_arrays() {
        let empty: Array1<i32> = Array1::from(vec![]);
        let expected: Array1<i32> = Array1::from(vec![]);
        assert_eq!(
            reduce_joint_space_compact(&[empty.clone(), empty]),
            expected
        );
    }

    #[rstest]
    #[case(1)]
    #[case(100)]
    #[case(10_000)]
    fn reduce_joint_space_compact_distinct_patterns(#[case] n: usize) {
        // Long input where every sample is a distinct joint pattern: all IDs unique
        // in order, regardless of packed or fallback path.
        let a = Array1::from((0..n as i32).collect::<Vec<_>>());
        let b = Array1::from((0..n as i32).rev().collect::<Vec<_>>());
        let result = reduce_joint_space_compact(&[a, b]);
        let expected = Array1::from((0..n as i32).collect::<Vec<_>>());
        assert_eq!(result, expected);
    }

    #[test]
    fn validate_declared_alphabet_handles_boundaries_and_negatives() {
        // Length 37 covers SIMD chunks plus the scalar tail on all targets.
        let valid: Vec<i32> = (0..37).map(|i| i % 5).collect();
        assert!(validate_declared_alphabet(&[valid.as_slice()], 5));
        assert!(validate_declared_alphabet(
            &[valid.as_slice(), valid.as_slice()],
            5
        ));
        for pos in 0..valid.len() {
            for bad in [-1, i32::MIN, 5, i32::MAX] {
                let mut data = valid.clone();
                data[pos] = bad;
                assert!(
                    !validate_declared_alphabet(&[data.as_slice()], 5),
                    "invalid value {bad} at position {pos} was accepted"
                );
            }
        }
        assert!(validate_declared_alphabet(&[&[0, 0, 0][..]], 1));
        assert!(!validate_declared_alphabet(&[&[0, 1][..]], 1));
        assert!(!validate_declared_alphabet(&[&[0, -1][..]], 1));
        assert!(!validate_declared_alphabet(&[valid.as_slice()], 0));
        if usize::BITS > 32 {
            assert!(!validate_declared_alphabet(&[valid.as_slice()], usize::MAX));
        }
    }
}
