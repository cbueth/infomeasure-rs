use crate::estimators::doc_macros::doc_snippets;
// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::estimators::approaches::discrete::counts::DiscreteCounts;
use crate::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use crate::estimators::approaches::discrete::discrete_utils::{DiscreteDataset, rows_as_vec};
use crate::estimators::traits::{GlobalValue, JointEntropy, LocalValues, OptionalLocalValues};
use ndarray::{Array1, Array2};
use rustc_hash::FxHashMap;
use statrs::function::gamma::{digamma, ln_gamma};

/// Group the observed counts by value: `(count, multiplicity)` sorted by count.
///
/// `neg_log_rho` and `bayes_expectation` only ever use counts through `f(n_i)`,
/// so summing over distinct values instead of all K patterns is exact and much
/// cheaper for large joint alphabets (D ≈ O(√N) vs K ≈ N).
fn count_histogram(counts: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
    let mut map: FxHashMap<usize, usize> = FxHashMap::default();
    for c in counts {
        *map.entry(c).or_insert(0) += 1;
    }
    let mut hist: Vec<(usize, usize)> = map.into_iter().collect();
    hist.sort_unstable();
    hist
}

/// NSB (Nemenman–Shafee–Bialek) entropy estimator for discrete data (natural log base).
///
/// ## Theory
///
/// The Nemenman-Shafee-Bialek (NSB) estimator [Nemenman et al., 2002](crate::guide::references#nsb2002) is a Bayesian approach designed
/// for extremely undersampled data. It addresses the "problem of priors" in entropy estimation
/// by using a mixture of Dirichlet priors that results in a nearly flat prior over the
/// entropy itself.
///
/// The estimator computes the expectation of entropy by integrating over the concentration
/// parameter $\beta$:
///
/// $$\hat{H}_{NSB} = \frac{\int \langle H \rangle_{\beta} \rho(\beta \mid \mathbf{n}) \, d\beta}{\int \rho(\beta \mid \mathbf{n}) \, d\beta}$$
///
/// where:
/// - $\langle H \rangle_{\beta}$ is the expected entropy for a given $\beta$.
/// - $\rho(\beta \mid \mathbf{n})$ is the posterior weight of $\beta$ given the counts $\mathbf{n}$.
/// - $\beta$ is the parameter of the symmetric Dirichlet prior $\mathrm{Dir}(\beta)$.
///
/// This implementation uses adaptive Gauss–Kronrod (15-point) integration, mirroring
/// SciPy's `quad`, and a Brent root-find for the log-ρ extremum.
///
#[doc = doc_snippets!(discrete_guide_ref)]
pub struct NsbEntropy {
    dataset: DiscreteDataset,
    k_override: Option<usize>,
    tol: f64,
    /// `(count, multiplicity)` over the observed counts; see [`count_histogram`].
    hist: Vec<(usize, usize)>,
}

impl crate::estimators::approaches::discrete::ResampleData for NsbEntropy {
    fn raw_data(&self) -> &Array1<i32> {
        &self.dataset.data
    }
    fn with_data(&self, data: Array1<i32>) -> Self {
        let mut est = Self::new(data, self.k_override);
        est.tol = self.tol;
        est
    }
}

impl NsbEntropy {
    fn from_dataset(dataset: DiscreteDataset, k_override: Option<usize>) -> Self {
        let hist = count_histogram(dataset.counts.values().copied());
        Self {
            dataset,
            k_override,
            tol: 1e-9,
            hist,
        }
    }

    pub fn new(data: Array1<i32>, k_override: Option<usize>) -> Self {
        let dataset = DiscreteDataset::from_data(data);
        Self::from_dataset(dataset, k_override)
    }

    /// Borrowed, global-value-only variant of [`NsbEntropy::new`] that avoids
    /// an N-copy of the observations.
    pub fn from_slice(data: &[i32], k_override: Option<usize>) -> Self {
        Self::from_dataset(
            DiscreteDataset::from_borrowed_histogram_without_dist(data),
            k_override,
        )
    }

    /// Borrowed, global-value-only variant with a known alphabet (`0..alphabet`);
    /// falls back to the general borrowed histogram if a code is out of range.
    pub fn from_slice_with_alphabet(
        data: &[i32],
        alphabet: usize,
        k_override: Option<usize>,
    ) -> Self {
        Self::from_dataset(
            DiscreteDataset::from_borrowed_histogram_with_alphabet_without_dist(data, alphabet),
            k_override,
        )
    }

    /// Global-value-only construction from validated support labels and counts.
    pub fn from_counts(counts: &DiscreteCounts, k_override: Option<usize>) -> Self {
        Self::from_dataset(
            DiscreteDataset::from_labeled_counts_without_dist(
                counts.labels(),
                counts.counts(),
                counts.total(),
            ),
            k_override,
        )
    }

    fn neg_log_rho(&self, beta: f64, k: usize, n: usize) -> f64 {
        let kappa = (k as f64) * beta;
        // -(ln Γ(κ) - ln Γ(N+κ))
        let mut result = -(ln_gamma(kappa) - ln_gamma(n as f64 + kappa));
        // -Σ n_i * (ln Γ(n_i + β) - ln Γ(β)), grouped by distinct count value.
        let ln_g_beta = ln_gamma(beta);
        let mut sum_terms = 0.0_f64;
        for &(c, m) in &self.hist {
            sum_terms += (m as f64) * (c as f64) * (ln_gamma(c as f64 + beta) - ln_g_beta);
        }
        result -= sum_terms;
        result
    }

    fn dxi(&self, beta: f64, k: usize) -> f64 {
        // dξ/dβ = K * ψ1(1 + Kβ) - ψ1(1 + β), where ψ1 is polygamma(1, .) (trigamma)
        let kb = (k as f64) * beta;
        (k as f64) * trigamma(1.0 + kb) - trigamma(1.0 + beta)
    }

    fn bayes_expectation(&self, beta: f64) -> f64 {
        // E[H] = ψ(Σα_i + 1) - (1/Σα_i) Σ(α_i ψ(α_i + 1)), where α_i = n_i + β.
        // Σ runs over the observed patterns (grouped by count value).
        let total_alpha = (self.dataset.n as f64) + (self.dataset.k as f64) * beta;
        let mut sum_term = 0.0_f64;
        for &(c, m) in &self.hist {
            let ai = (c as f64) + beta;
            sum_term += (m as f64) * ai * digamma(ai + 1.0);
        }
        digamma(total_alpha + 1.0) - (sum_term / total_alpha)
    }

    /// Find the extremum of log ρ by locating the root of
    /// `K/K0 - ψ(K0 + N) + ψ(K0)` on `[0.1, K]` via Brent's method
    /// (matching Python's `scipy.optimize.root_scalar(..., method="brentq")`).
    fn find_extremum_k0(&self, k: usize, n: usize) -> f64 {
        let func = |k0: f64| (k as f64) / k0 - digamma(k0 + n as f64) + digamma(k0);

        // Brent's method operates on a bracket [a, b] with f(a) and f(b) of
        // opposite sign. If the initial bracket does not straddle the root,
        // fall back to a coarse scan (matches Python's brentq fallback).
        let mut a = 0.1_f64;
        let mut b = k as f64;
        let mut fa = func(a);
        let mut fb = func(b);
        if fa * fb >= 0.0 {
            let steps = 64usize;
            let step = (b - a) / (steps as f64);
            let mut t = a;
            let mut best = a;
            let mut best_v = f64::INFINITY;
            for _ in 0..=steps {
                let v = func(t).abs();
                if v < best_v {
                    best_v = v;
                    best = t;
                }
                t += step;
            }
            return best;
        }

        // Brent's method (Numerical Recipes `zbrent`, equivalent to SciPy's
        // `brentq`). Maintains a bracket `[b, c]` with f(b)·f(c) < 0 at all
        // times, combining inverse quadratic interpolation with bisection.
        let mut c = b;
        let mut fc = fb;
        let mut d = b - a;
        let mut e = b - a;
        const TOL: f64 = 1e-12;
        const ITMAX: usize = 100;

        for _ in 0..ITMAX {
            if (fb > 0.0) == (fc > 0.0) {
                // The root lies between b and c; discard a and re-bracket.
                c = a;
                fc = fa;
                d = b - a;
                e = d;
            }
            if fc.abs() < fb.abs() {
                a = b;
                b = c;
                c = a;
                fa = fb;
                fb = fc;
                fc = fa;
            }
            let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * TOL;
            let xm = 0.5 * (c - b);
            if xm.abs() <= tol1 || fb == 0.0 {
                return b;
            }

            if e.abs() >= tol1 && fa.abs() > fb.abs() {
                // Attempt inverse quadratic interpolation.
                let s = fb / fa;
                let (mut p, mut q);
                if a == c {
                    p = 2.0 * xm * s;
                    q = 1.0 - s;
                } else {
                    q = fa / fc;
                    let r = fb / fc;
                    p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0));
                    q = (q - 1.0) * (r - 1.0) * (s - 1.0);
                }
                if p > 0.0 {
                    q = -q;
                }
                p = p.abs();
                let min1 = 3.0 * xm * q - (tol1 * q).abs();
                let min2 = (e * q).abs();
                if 2.0 * p < min1.min(min2) {
                    e = d;
                    d = p / q;
                } else {
                    d = xm;
                    e = d;
                }
            } else {
                // Bisection.
                d = xm;
                e = d;
            }
            a = b;
            fa = fb;
            b += if d.abs() >= tol1 {
                d
            } else if xm >= 0.0 {
                tol1
            } else {
                -tol1
            };
            fb = func(b);
        }
        b
    }

    fn find_l0(&self, k: usize, n: usize) -> f64 {
        let extremum_k0 = self.find_extremum_k0(k, n);
        let extremum_beta = extremum_k0 / (k as f64);
        self.neg_log_rho(extremum_beta, k, n)
    }
}

impl GlobalValue for NsbEntropy {
    fn global_value(&self) -> f64 {
        let n = self.dataset.n;
        let k_obs = self.dataset.k;
        let k = self.k_override.unwrap_or(k_obs);
        if n == 0 || k == 0 {
            return f64::NAN;
        }
        let coincidences = (n as i64) - (k as i64);
        // If coincidences <= 0, NSB is still defined as long as k > 0 and n > 0.
        // However, Python returns NaN for coincidences == 0 in some cases, but not others.
        // Actually, looking at Python NSB tests:
        // test_nsb_k_parameter_no_coincidences_with_k:
        // result_k10 (K=10, N=5) -> works
        // result_k5 (K=5, N=5) -> NaN
        // result_k3 (K=3, N=5) -> works
        if coincidences == 0 {
            return f64::NAN;
        }

        // Integration bounds (mirror Python code): 0 .. ln K
        let upper = (k as f64).ln();
        if !upper.is_finite() || upper <= 0.0 {
            return f64::NAN;
        }

        let l0 = self.find_l0(k, n);
        // Numerator and denominator share `exp(-ρ+l0)·dξ`, so integrate both in a
        // single adaptive pass: each node evaluates `neg_log_rho`/`dxi` once and
        // the numerator additionally multiplies by the Bayes mean.
        let integrand = |beta: f64| {
            let common = ((-(self.neg_log_rho(beta, k, n)) + l0).exp()) * self.dxi(beta, k);
            (common, common * self.bayes_expectation(beta))
        };

        // Avoid singularity at beta=0 by starting slightly above 0.
        let a = 1e-8;
        let (den, num) = adaptive_gk15_dual(&integrand, a, upper, self.tol, MAX_INTERVALS);

        if den == 0.0 || !den.is_finite() {
            return f64::NAN;
        }
        num / den
    }
}

/// Maximum number of subintervals the global adaptive integrator will create.
/// The recursion used to bisect every interval whose *local* error estimate
/// exceeded the level tolerance, which over-refined the flat regions and hit
/// `2^12` intervals near the β→0 singularity. The global scheme splits the
/// single worst interval until the summed error is below the tolerance or this
/// cap is reached, matching what `dqags`/`scipy.quad` do with `limit`.
const MAX_INTERVALS: usize = 500;

/// Abscissae, Kronrod weights and embedded Gauss weights of the 15-point
/// Gauss–Kronrod rule (QUADPACK `dqk15`). Only the positive abscissae are given;
/// the rule is symmetric about the origin. The centre abscissa is `XGK[7] = 0`.
///
/// Ordering matches the authoritative `dqk15.f` (evaluated with 80-digit
/// arithmetic by L. W. Fullerton, Bell Labs, 1981):
/// - `XGK` = `[xgk1, xgk2, ..., xgk8]` (even indices are the embedded Gauss nodes)
/// - `WGK` = `[wgk1, wgk2, ..., wgk8]`
/// - `WG`  = `[wg1, wg2, wg3, wg4]` (7-point Gauss weights; `WG[3]` is the centre)
const XGK: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
];
const WGK: [f64; 8] = [
    0.022_935_322_010_529_2,
    0.063_092_092_629_978_6,
    0.104_790_010_322_250_2,
    0.140_653_259_715_525_9,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_8,
];
const WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

/// Evaluate a single 15-point Gauss–Kronrod interval for a two-component
/// integrand, returning `((integral_den, integral_num), (err_den, err_num))`.
///
/// The numerator and denominator of the NSB estimate share the same nodes, so
/// evaluating both here halves the `neg_log_rho`/`dxi` work compared with two
/// independent integrations.
#[allow(clippy::type_complexity)]
fn gk15_dual<F: Fn(f64) -> (f64, f64)>(f: &F, a: f64, b: f64) -> ((f64, f64), (f64, f64)) {
    let center = 0.5 * (a + b);
    let half = 0.5 * (b - a);

    let (c_den, c_num) = f(center);
    let mut rk_den = c_den * WGK[7]; // centre uses wgk(8)
    let mut rg_den = c_den * WG[3]; // centre uses wg(4)
    let mut rk_num = c_num * WGK[7];
    let mut rg_num = c_num * WG[3];

    // dqk15 loop 1: the odd-indexed abscissae XGK[1], XGK[3], XGK[5] carry both
    // Gauss weights WG[0..2] and Kronrod weights WGK[1], WGK[3], WGK[5].
    for (j, &wg) in WG.iter().take(3).enumerate() {
        let node = 2 * j + 1;
        let absc = half * XGK[node];
        let (ld, ln) = f(center - absc);
        let (rd, rn) = f(center + absc);
        let fs_den = ld + rd;
        let fs_num = ln + rn;
        rg_den += wg * fs_den;
        rk_den += WGK[node] * fs_den;
        rg_num += wg * fs_num;
        rk_num += WGK[node] * fs_num;
    }

    // dqk15 loop 2: the even-indexed abscissae XGK[0], XGK[2], XGK[4], XGK[6]
    // are Kronrod-only nodes.
    for (j, &wgk) in WGK.iter().take(7).step_by(2).enumerate() {
        let node = 2 * j;
        let absc = half * XGK[node];
        let (ld, ln) = f(center - absc);
        let (rd, rn) = f(center + absc);
        let fs_den = ld + rd;
        let fs_num = ln + rn;
        rk_den += wgk * fs_den;
        rk_num += wgk * fs_num;
    }

    let res_den = rk_den * half;
    let err_den = (rk_den - rg_den).abs() * half;
    let res_num = rk_num * half;
    let err_num = (rk_num - rg_num).abs() * half;
    ((res_den, res_num), (err_den, err_num))
}

/// Global adaptive Gauss–Kronrod 15 integration of a two-component integrand.
///
/// Keeps a set of subintervals and repeatedly bisects the one with the largest
/// error estimate until the summed error is below `tol` or `limit` intervals
/// exist, then returns the summed `(den, num)` integrals. This is the `dqags`
/// strategy (minus extrapolation): it spends evaluations only where the error
/// is, whereas the previous per-level recursion over-refined flat regions and
/// saturated at `2^12` intervals against the β→0 singularity.
fn adaptive_gk15_dual<F: Fn(f64) -> (f64, f64)>(
    f: &F,
    a: f64,
    b: f64,
    tol: f64,
    limit: usize,
) -> (f64, f64) {
    // (a, b, res_den, res_num, err_den, err_num)
    let ((den, num), (err_den, err_num)) = gk15_dual(f, a, b);
    let mut intervals = vec![(a, b, den, num, err_den, err_num)];
    let (mut total_den, mut total_num) = (den, num);
    let mut total_err = err_den.max(err_num);

    while intervals.len() < limit && total_err > tol {
        let idx = intervals
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| {
                x.4.max(x.5)
                    .partial_cmp(&y.4.max(y.5))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .expect("non-empty");
        let (ia, ib, iden, inum, _, _) = intervals.swap_remove(idx);
        total_den -= iden;
        total_num -= inum;
        let mid = 0.5 * (ia + ib);
        let ((ld, ln), (led, len)) = gk15_dual(f, ia, mid);
        let ((rd, rn), (red, ren)) = gk15_dual(f, mid, ib);
        intervals.push((ia, mid, ld, ln, led, len));
        intervals.push((mid, ib, rd, rn, red, ren));
        total_den += ld + rd;
        total_num += ln + rn;
        total_err = intervals.iter().map(|it| it.4.max(it.5)).sum();
    }
    (total_den, total_num)
}

impl LocalValues for NsbEntropy {
    fn local_values(&self) -> Array1<f64> {
        self.dataset.require_local_data("NSB");
        Array1::zeros(0)
    }
}

impl JointEntropy for NsbEntropy {
    type Source = Array1<i32>;
    type Params = Option<usize>; // k_override

    fn joint_entropy(series: &[Self::Source], params: Self::Params) -> f64 {
        if series.is_empty() {
            return 0.0;
        }
        let joint_codes = reduce_joint_space_compact(series);
        let disc = NsbEntropy::new(joint_codes, params);
        disc.global_value()
    }
}

/// Trigamma function ψ1(x) = d^2/dx^2 ln Γ(x)
/// Implementation using recurrence to x>=8 plus asymptotic series expansion.
fn trigamma(mut x: f64) -> f64 {
    // Our use cases have x > 0 (1 + beta, 1 + K*beta), but guard minimal values
    if !x.is_finite() {
        return f64::NAN;
    }
    let mut acc = 0.0_f64;
    // Use recurrence: ψ1(x) = ψ1(x+1) + 1/x^2, so accumulate 1/x^2 while increasing x
    while x < 8.0 {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    // Asymptotic expansion at large x
    let z = 1.0 / x;
    let z2 = z * z;
    let mut series = z + 0.5 * z2 + (1.0 / 6.0) * z2 * z; // 1/x + 1/(2x^2) + 1/(6x^3)
    let z5 = z2 * z2 * z; // 1/x^5
    let z7 = z5 * z2; // 1/x^7
    let z9 = z7 * z2; // 1/x^9
    let z11 = z9 * z2; // 1/x^11
    series += -(1.0 / 30.0) * z5 + (1.0 / 42.0) * z7 - (1.0 / 30.0) * z9 + (5.0 / 66.0) * z11;
    acc + series
}

impl NsbEntropy {
    /// Build a vector of NsbEntropy estimators, one per row of a 2D array.
    pub fn from_rows(data: Array2<i32>, k_override: Option<usize>) -> Vec<Self> {
        rows_as_vec(data)
            .into_iter()
            .map(|row| Self::new(row, k_override))
            .collect()
    }
}

impl OptionalLocalValues for NsbEntropy {
    fn supports_local(&self) -> bool {
        false
    }
    fn local_values_opt(&self) -> Result<Array1<f64>, &'static str> {
        Err(
            "Local values are not supported for NSB estimator as it averages over Dirichlet priors.",
        )
    }
}
