// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Builder API for the dense direct discrete-MLE path.
//!
//! The timing-optimised builder must return the *same* values as the generic
//! constructors, with or without a declared alphabet, and the global-only
//! terminal must refuse local values instead of returning garbage.

use approx::assert_relative_eq;
use infomeasure::estimators::mutual_information::MutualInformation;
use infomeasure::estimators::traits::{GlobalValue, LocalValues, OptionalLocalValues};
use infomeasure::estimators::transfer_entropy::TransferEntropy;
use ndarray::Array1;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rstest::rstest;

fn codes(n: usize, states: i32, seed: u64) -> Vec<i32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n).map(|_| rng.gen_range(0..states)).collect()
}

fn assert_close(a: f64, b: f64, ctx: &str) {
    let ok = (a - b).abs() <= 1e-12 + 1e-10 * a.abs().max(b.abs());
    assert!(ok, "{ctx}: {a} vs {b}");
}

/// Declaring the alphabet must not change the value, and the builder must agree
/// with the generic constructor.
#[rstest]
fn cmi_builder_global_matches_generic(#[values(5, 10, 25)] states: i32) {
    let x = codes(400, states, 1);
    let y = codes(400, states, 2);
    let z = codes(400, states, 3);

    let generic = MutualInformation::new_cmi_discrete_mle(
        &[Array1::from(x.clone()), Array1::from(y.clone())],
        &Array1::from(z.clone()),
    )
    .global_value();

    let inferred = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .global_only()
        .global_value();
    let known = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(states as usize)
        .global_only()
        .global_value();

    assert_close(generic, inferred, "inferred");
    assert_close(generic, known, "known alphabet");
}

/// The local-capable terminal reproduces the generic local values too.
#[rstest]
fn cmi_builder_build_matches_generic_local(#[values(2, 3, 5)] states: i32) {
    let x = codes(300, states, 11);
    let y = codes(300, states, 12);
    let z = codes(300, states, 13);

    let generic = MutualInformation::new_cmi_discrete_mle(
        &[Array1::from(x.clone()), Array1::from(y.clone())],
        &Array1::from(z.clone()),
    )
    .local_values();

    let built = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(states as usize)
        .build();
    let built_global = built.global_value();
    let built_local = built.local_values();

    let generic_global = MutualInformation::new_cmi_discrete_mle(
        &[Array1::from(x.clone()), Array1::from(y.clone())],
        &Array1::from(z.clone()),
    )
    .global_value();

    assert_close(generic_global, built_global, "global");
    assert_eq!(generic.len(), built_local.len());
    for (a, b) in generic.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-12, max_relative = 1e-10);
    }
}

/// The global-only terminal must not pretend to support local values.
#[test]
fn cmi_global_only_refuses_local_values() {
    let x = codes(50, 4, 21);
    let y = codes(50, 4, 22);
    let z = codes(50, 4, 23);

    let global = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(4)
        .global_only();

    assert!(!global.supports_local());
    assert!(global.local_values_opt().is_err());
    assert_close(
        global.global_value(),
        MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
            .with_alphabet(4)
            .build()
            .global_value(),
        "global-only vs local terminal",
    );
}

/// Transfer entropy: builder matches the generic constructor across embed
/// parameters, including strided (step > 1) embeddings.
#[rstest]
fn te_builder_matches_generic(
    #[values((1, 1, 1), (2, 1, 1), (1, 2, 2), (2, 2, 3), (3, 2, 1))] params: (usize, usize, usize),
) {
    let (l, k, tau) = params;
    let states = 4;
    let source = codes(500, states, 31);
    let dest = codes(500, states, 32);

    let generic = TransferEntropy::new_discrete_mle(
        &Array1::from(source.clone()),
        &Array1::from(dest.clone()),
        l,
        k,
        tau,
    )
    .global_value();

    let built = TransferEntropy::te_discrete_mle(&source, &dest, l, k, tau)
        .with_alphabet(states as usize)
        .global_only()
        .global_value();

    assert_close(generic, built, "te");
}

/// Conditional transfer entropy: builder matches the generic constructor.
#[rstest]
fn cte_builder_matches_generic(
    #[values((1, 1, 1, 1), (2, 1, 1, 1), (1, 2, 2, 2), (2, 2, 1, 3))] params: (
        usize,
        usize,
        usize,
        usize,
    ),
) {
    let (l, k, m, tau) = params;
    let states = 3;
    let source = codes(400, states, 41);
    let dest = codes(400, states, 42);
    let cond = codes(400, states, 43);

    let generic = TransferEntropy::new_cte_discrete_mle(
        &Array1::from(source.clone()),
        &Array1::from(dest.clone()),
        &Array1::from(cond.clone()),
        l,
        k,
        m,
        tau,
    )
    .global_value();

    let built = TransferEntropy::cte_discrete_mle(&source, &dest, &cond, l, k, m, tau)
        .with_alphabet(states as usize)
        .global_only()
        .global_value();

    assert_close(generic, built, "cte");
}

/// Beyond the dense cap the builder must fall back to the generic estimator
/// and still return the same value.
#[test]
fn cmi_builder_falls_back_beyond_cap() {
    let states = 128usize;
    let x = codes(300, states as i32, 51);
    let y = codes(300, states as i32, 52);
    let z = codes(300, states as i32, 53);

    let generic = MutualInformation::new_cmi_discrete_mle(
        &[Array1::from(x.clone()), Array1::from(y.clone())],
        &Array1::from(z.clone()),
    )
    .global_value();

    let global = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(states)
        .global_only();
    assert!(!global.supports_local());
    assert_close(generic, global.global_value(), "fallback global");

    let built = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(states)
        .build()
        .global_value();
    assert_close(generic, built, "fallback build");
}

/// Sanity: conditionally independent series give (near) zero CMI.
#[test]
fn cmi_conditionally_independent_is_zero() {
    let states = 5usize;
    let z = codes(500, 3, 61);
    let x = codes(500, states as i32, 62);
    let y = codes(500, states as i32, 63);

    let cmi = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(states)
        .global_only()
        .global_value();
    assert!(cmi.abs() < 0.05, "cmi={cmi}");
}

/// MI: declared alphabet and global-only terminal agree with the generic
/// constructor, for bivariate and multivariate variants.
#[rstest]
fn mi_builder_global_matches_generic(#[values(2, 5, 10)] states: i32) {
    let x = codes(400, states, 71);
    let y = codes(400, states, 72);
    let w = codes(400, states, 73);

    let generic_xy =
        MutualInformation::new_discrete_mle(&[Array1::from(x.clone()), Array1::from(y.clone())])
            .global_value();
    let builder_xy = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(states as usize)
        .global_only()
        .global_value();
    assert_close(generic_xy, builder_xy, "mi xy");

    let generic_xyw = MutualInformation::new_discrete_mle(&[
        Array1::from(x.clone()),
        Array1::from(y.clone()),
        Array1::from(w.clone()),
    ])
    .global_value();
    let builder_xyw = MutualInformation::mi_discrete_mle(&[&x, &y, &w])
        .with_alphabet(states as usize)
        .global_only()
        .global_value();
    assert_close(generic_xyw, builder_xyw, "mi xyw");

    let inferred = MutualInformation::mi_discrete_mle(&[&x, &y])
        .global_only()
        .global_value();
    assert_close(generic_xy, inferred, "mi inferred");
}

/// MI: the local-capable terminal reproduces the generic local values.
#[test]
fn mi_builder_build_matches_generic_local() {
    let states = 4i32;
    let x = codes(300, states, 81);
    let y = codes(300, states, 82);

    let generic =
        MutualInformation::new_discrete_mle(&[Array1::from(x.clone()), Array1::from(y.clone())]);
    let generic_local = generic.local_values();

    let built = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(states as usize)
        .build();
    assert_close(generic.global_value(), built.global_value(), "mi global");
    let built_local = built.local_values();
    assert_eq!(generic_local.len(), built_local.len());
    for (a, b) in generic_local.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-12, max_relative = 1e-10);
    }
}

/// MI: the global-only terminal refuses local values and matches the local
/// terminal's average.
#[test]
fn mi_global_only_refuses_local_values() {
    let x = codes(50, 3, 91);
    let y = codes(50, 3, 92);
    let global = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(3)
        .global_only();
    assert!(!global.supports_local());
    assert!(global.local_values_opt().is_err());
    assert_close(
        global.global_value(),
        MutualInformation::mi_discrete_mle(&[&x, &y])
            .with_alphabet(3)
            .build()
            .global_value(),
        "mi global-only vs local",
    );
}

/// MI: beyond the dense cap the builder falls back to the generic estimator.
#[test]
fn mi_builder_falls_back_beyond_cap() {
    let states = 2048usize;
    let x = codes(300, 16, 93); // only 16 used states, but declared alphabet is huge
    let y = codes(300, 16, 94);

    // With a declared alphabet far above the cap, both terminals must fall back
    // and agree with the generic value.
    let global = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(states)
        .global_only();
    assert!(!global.supports_local());

    let inferred = MutualInformation::mi_discrete_mle(&[&x, &y])
        .global_only()
        .global_value();
    let built = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(states)
        .build()
        .global_value();
    // Fallback computes the same reduced-code MI as the inferred dense path.
    assert_close(inferred, built, "mi fallback");
}

/// Sanity: independent MI is (near) zero, self-MI equals the entropy.
#[test]
fn mi_independent_is_zero_and_self_is_entropy() {
    let x = codes(500, 5, 95);
    let y = codes(500, 5, 96);
    let mi = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(5)
        .global_only()
        .global_value();
    assert!(mi.abs() < 0.05, "mi={mi}");

    let self_mi = MutualInformation::mi_discrete_mle(&[&x, &x])
        .with_alphabet(5)
        .global_only()
        .global_value();
    let h = infomeasure::estimators::entropy::Entropy::new_discrete_from_slice(&x).global_value();
    assert_close(self_mi, h, "I(x;x)=H(x)");
}

/// Bivariate dense MI: alphabet sweep — declared alphabet and inferred range both
/// match the generic constructor across state counts and sizes.
#[rstest]
fn mi_bivariate_alphabet_sweep_matches_generic(
    #[values(5, 10, 25, 50, 200)] states: i32,
    #[values(50, 400, 5000)] n: usize,
) {
    let x = codes(n, states, 101 + states as u64 * 7 + n as u64);
    let y = codes(n, states, 202 + states as u64 * 13 + n as u64);

    let generic =
        MutualInformation::new_discrete_mle(&[Array1::from(x.clone()), Array1::from(y.clone())])
            .global_value();
    let known = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(states as usize)
        .global_only()
        .global_value();
    let inferred = MutualInformation::mi_discrete_mle(&[&x, &y])
        .global_only()
        .global_value();

    assert_close(generic, known, "known alphabet");
    assert_close(generic, inferred, "inferred alphabet");
}

/// Bivariate dense MI: tie-heavy / degenerate inputs match the generic
/// constructor (self-MI, constant columns, duplicated patterns, single symbol).
#[rstest]
fn mi_bivariate_tie_heavy_matches_generic(#[values(5, 10, 50)] states: i32) {
    let n = 1000usize;
    let x = codes(n, states, 300 + states as u64);
    let duplicated: Vec<i32> = (0..n).map(|i| x[i % 3]).collect();

    let pairs: [(Vec<i32>, Vec<i32>); 4] = [
        (x.clone(), x.clone()),           // perfect dependence: I(x;x)=H(x)
        (x.clone(), vec![0; n]),          // constant second column
        (x.clone(), vec![states - 1; n]), // constant (max symbol)
        (x.clone(), duplicated),          // duplicated short pattern
    ];

    for (a, b) in pairs {
        let generic = MutualInformation::new_discrete_mle(&[
            Array1::from(a.clone()),
            Array1::from(b.clone()),
        ])
        .global_value();
        let known = MutualInformation::mi_discrete_mle(&[&a, &b])
            .with_alphabet(states as usize)
            .global_only()
            .global_value();
        let inferred = MutualInformation::mi_discrete_mle(&[&a, &b])
            .global_only()
            .global_value();
        assert_close(generic, known, "known alphabet (tie)");
        assert_close(generic, inferred, "inferred (tie)");
    }
}

/// The bivariate global path must be bit-for-bit identical to the local-value
/// dense path (same counts, same summation order).
#[rstest]
fn mi_bivariate_global_matches_local_build_exactly(#[values(2, 5, 10, 25)] states: i32) {
    let n = 2000usize;
    let x = codes(n, states, 401 + states as u64);
    let y = codes(n, states, 402 + states as u64);

    let global = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(states as usize)
        .global_only()
        .global_value();
    let build = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(states as usize)
        .build()
        .global_value();
    assert_eq!(global, build);
}

/// A declared alphabet that does not cover the input (negative code, positive
/// out-of-range code, or an empty alphabet) must fall back to the inferred /
/// generic path instead of indexing out of bounds or returning a wrong value.
#[rstest]
fn mi_builder_invalid_declared_alphabet_falls_back(#[values(0, 1, 2, 3)] kind: usize) {
    let states = 4i32;
    let mut x = codes(200, states, 501);
    let mut y = codes(200, states, 502);
    let alphabet = match kind {
        0 => {
            x[0] = -1;
            states as usize
        }
        1 => {
            x[3] = states;
            states as usize
        }
        2 => {
            y[7] = 99;
            states as usize
        }
        _ => {
            y[11] = -5;
            0
        }
    };

    let generic =
        MutualInformation::new_discrete_mle(&[Array1::from(x.clone()), Array1::from(y.clone())]);
    let expected = generic.global_value();

    let inferred = MutualInformation::mi_discrete_mle(&[&x, &y])
        .global_only()
        .global_value();
    assert_close(expected, inferred, "mi invalid inferred");

    let global = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(alphabet)
        .global_only();
    assert!(!global.supports_local());
    assert!(global.local_values_opt().is_err());
    assert_close(
        expected,
        global.global_value(),
        "mi invalid declared global",
    );

    let built = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(alphabet)
        .build();
    assert_close(expected, built.global_value(), "mi invalid declared build");

    let generic_local = generic.local_values();
    let built_local = built.local_values();
    assert_eq!(generic_local.len(), built_local.len());
    for (a, b) in generic_local.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }
}

/// Invalid declared alphabets in the CMI builder fall back to the generic
/// inferred estimator and agree with the owned constructor.
#[rstest]
fn cmi_builder_invalid_declared_alphabet_falls_back(#[values(0, 1, 2, 3)] kind: usize) {
    let states = 4i32;
    let mut x = codes(200, states, 511);
    let mut y = codes(200, states, 512);
    let mut z = codes(200, states, 513);
    let alphabet = match kind {
        0 => {
            x[0] = -1;
            states as usize
        }
        1 => {
            y[5] = states;
            states as usize
        }
        2 => {
            z[9] = -3;
            states as usize
        }
        _ => {
            x[2] = 17;
            0
        }
    };

    let generic = MutualInformation::new_cmi_discrete_mle(
        &[Array1::from(x.clone()), Array1::from(y.clone())],
        &Array1::from(z.clone()),
    );
    let expected = generic.global_value();

    let inferred = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .global_only()
        .global_value();
    assert_close(expected, inferred, "cmi invalid inferred");

    let global = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(alphabet)
        .global_only();
    assert!(!global.supports_local());
    assert!(global.local_values_opt().is_err());
    assert_close(
        expected,
        global.global_value(),
        "cmi invalid declared global",
    );

    let built = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(alphabet)
        .build();
    assert_close(expected, built.global_value(), "cmi invalid declared build");

    let generic_local = generic.local_values();
    let built_local = built.local_values();
    assert_eq!(generic_local.len(), built_local.len());
    for (a, b) in generic_local.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }
}

/// Invalid declared alphabets in the TE builder fall back safely.
#[rstest]
fn te_builder_invalid_declared_alphabet_falls_back(#[values(0, 1, 2)] kind: usize) {
    let states = 3i32;
    let mut source = codes(300, states, 521);
    let mut dest = codes(300, states, 522);
    let alphabet = match kind {
        0 => {
            source[0] = -2;
            states as usize
        }
        1 => {
            dest[4] = states;
            states as usize
        }
        _ => {
            dest[8] = -7;
            0
        }
    };

    let generic = TransferEntropy::new_discrete_mle(
        &Array1::from(source.clone()),
        &Array1::from(dest.clone()),
        1,
        1,
        1,
    );
    let expected = generic.global_value();

    let inferred = TransferEntropy::te_discrete_mle(&source, &dest, 1, 1, 1)
        .global_only()
        .global_value();
    assert_close(expected, inferred, "te invalid inferred");

    let declared = TransferEntropy::te_discrete_mle(&source, &dest, 1, 1, 1)
        .with_alphabet(alphabet)
        .global_only();
    assert!(!declared.supports_local());
    assert!(declared.local_values_opt().is_err());
    assert_close(
        expected,
        declared.global_value(),
        "te invalid declared global",
    );

    let built = TransferEntropy::te_discrete_mle(&source, &dest, 1, 1, 1)
        .with_alphabet(alphabet)
        .build();
    assert_close(expected, built.global_value(), "te invalid declared build");
}

/// Invalid declared alphabets in the CTE builder fall back safely.
#[rstest]
fn cte_builder_invalid_declared_alphabet_falls_back(#[values(0, 1, 2)] kind: usize) {
    let states = 3i32;
    let mut source = codes(300, states, 531);
    let mut dest = codes(300, states, 532);
    let mut cond = codes(300, states, 533);
    let alphabet = match kind {
        0 => {
            source[1] = -1;
            states as usize
        }
        1 => {
            cond[3] = states + 2;
            states as usize
        }
        _ => {
            dest[6] = -9;
            0
        }
    };

    let generic = TransferEntropy::new_cte_discrete_mle(
        &Array1::from(source.clone()),
        &Array1::from(dest.clone()),
        &Array1::from(cond.clone()),
        1,
        1,
        1,
        1,
    );
    let expected = generic.global_value();

    let inferred = TransferEntropy::cte_discrete_mle(&source, &dest, &cond, 1, 1, 1, 1)
        .global_only()
        .global_value();
    assert_close(expected, inferred, "cte invalid inferred");

    let declared = TransferEntropy::cte_discrete_mle(&source, &dest, &cond, 1, 1, 1, 1)
        .with_alphabet(alphabet)
        .global_only();
    assert!(!declared.supports_local());
    assert!(declared.local_values_opt().is_err());
    assert_close(
        expected,
        declared.global_value(),
        "cte invalid declared global",
    );

    let built = TransferEntropy::cte_discrete_mle(&source, &dest, &cond, 1, 1, 1, 1)
        .with_alphabet(alphabet)
        .build();
    assert_close(expected, built.global_value(), "cte invalid declared build");
}

fn wide_codes(n: usize, seed: u64) -> Vec<i32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|i| match i % 8 {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => 0,
            3 => -1,
            4 => 1_000_000_000,
            5 => -1_000_000_000,
            6 => 42,
            _ => rng.gen_range(-2..3),
        })
        .collect()
}

/// Wide labels (including `i32::MIN`/`i32::MAX`) with an invalid declared
/// alphabet must take the safe generic fallback without overflowing the
/// reduction arithmetic, for MI and CMI including local-value parity.
#[test]
fn mi_cmi_wide_labels_invalid_alphabet_fall_back_safely() {
    let n = 160;
    let x = wide_codes(n, 601);
    let y = wide_codes(n, 602);
    let z = wide_codes(n, 603);

    // MI
    let generic =
        MutualInformation::new_discrete_mle(&[Array1::from(x.clone()), Array1::from(y.clone())]);
    let expected = generic.global_value();
    assert!(expected.is_finite());
    let inferred = MutualInformation::mi_discrete_mle(&[&x, &y])
        .global_only()
        .global_value();
    assert_close(expected, inferred, "mi wide inferred");
    let declared = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(4)
        .global_only();
    assert_close(
        expected,
        declared.global_value(),
        "mi wide invalid declared global",
    );
    assert!(!declared.supports_local());
    assert!(declared.local_values_opt().is_err());
    let built = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(4)
        .build();
    assert_close(
        expected,
        built.global_value(),
        "mi wide invalid declared build",
    );
    let generic_local = generic.local_values();
    let built_local = built.local_values();
    assert_eq!(generic_local.len(), built_local.len());
    for (a, b) in generic_local.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }

    // CMI
    let generic = MutualInformation::new_cmi_discrete_mle(
        &[Array1::from(x.clone()), Array1::from(y.clone())],
        &Array1::from(z.clone()),
    );
    let expected = generic.global_value();
    assert!(expected.is_finite());
    let inferred = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .global_only()
        .global_value();
    assert_close(expected, inferred, "cmi wide inferred");
    let declared = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(4)
        .global_only();
    assert_close(
        expected,
        declared.global_value(),
        "cmi wide invalid declared global",
    );
    assert!(!declared.supports_local());
    assert!(declared.local_values_opt().is_err());
    let built = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(4)
        .build();
    assert_close(
        expected,
        built.global_value(),
        "cmi wide invalid declared build",
    );
    let generic_local = generic.local_values();
    let built_local = built.local_values();
    assert_eq!(generic_local.len(), built_local.len());
    for (a, b) in generic_local.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }
}

/// Wide labels with invalid declared alphabets across TE/CTE embed parameters
/// (including `step_size > 1` and history lengths > 1), with local parity for
/// the `.build()` terminal.
#[rstest]
fn te_cte_wide_labels_invalid_alphabet_fall_back_safely(
    #[values((1, 1, 1), (2, 1, 1), (1, 2, 2), (2, 2, 3))] params: (usize, usize, usize),
) {
    let (l, k, tau) = params;
    let n = 260;
    let source = wide_codes(n, 611);
    let dest = wide_codes(n, 612);
    let cond = wide_codes(n, 613);

    // TE
    let generic = TransferEntropy::new_discrete_mle(
        &Array1::from(source.clone()),
        &Array1::from(dest.clone()),
        l,
        k,
        tau,
    );
    let expected = generic.global_value();
    assert!(expected.is_finite());
    let inferred = TransferEntropy::te_discrete_mle(&source, &dest, l, k, tau)
        .global_only()
        .global_value();
    assert_close(expected, inferred, "te wide inferred");
    let declared = TransferEntropy::te_discrete_mle(&source, &dest, l, k, tau)
        .with_alphabet(4)
        .global_only();
    assert_close(
        expected,
        declared.global_value(),
        "te wide invalid declared global",
    );
    let built = TransferEntropy::te_discrete_mle(&source, &dest, l, k, tau)
        .with_alphabet(4)
        .build();
    assert_close(
        expected,
        built.global_value(),
        "te wide invalid declared build",
    );
    let generic_local = generic.local_values();
    let built_local = built.local_values();
    assert_eq!(generic_local.len(), built_local.len());
    for (a, b) in generic_local.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }

    // CTE
    let generic = TransferEntropy::new_cte_discrete_mle(
        &Array1::from(source.clone()),
        &Array1::from(dest.clone()),
        &Array1::from(cond.clone()),
        l,
        k,
        2,
        tau,
    );
    let expected = generic.global_value();
    assert!(expected.is_finite());
    let inferred = TransferEntropy::cte_discrete_mle(&source, &dest, &cond, l, k, 2, tau)
        .global_only()
        .global_value();
    assert_close(expected, inferred, "cte wide inferred");
    let declared = TransferEntropy::cte_discrete_mle(&source, &dest, &cond, l, k, 2, tau)
        .with_alphabet(4)
        .global_only();
    assert_close(
        expected,
        declared.global_value(),
        "cte wide invalid declared global",
    );
    let built = TransferEntropy::cte_discrete_mle(&source, &dest, &cond, l, k, 2, tau)
        .with_alphabet(4)
        .build();
    assert_close(
        expected,
        built.global_value(),
        "cte wide invalid declared build",
    );
    let generic_local = generic.local_values();
    let built_local = built.local_values();
    assert_eq!(generic_local.len(), built_local.len());
    for (a, b) in generic_local.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }
}

/// `alphabet == 0` is rejected up front and falls back safely for every dense
/// builder entry point.
#[test]
fn zero_declared_alphabet_falls_back_for_all_dense_builders() {
    let states = 3i32;
    let x = codes(120, states, 621);
    let y = codes(120, states, 622);
    let z = codes(120, states, 623);

    let expected =
        MutualInformation::new_discrete_mle(&[Array1::from(x.clone()), Array1::from(y.clone())])
            .global_value();
    let declared = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(0)
        .global_only();
    assert_close(expected, declared.global_value(), "mi zero alphabet");
    let built = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(0)
        .build();
    assert_close(expected, built.global_value(), "mi zero alphabet build");

    let expected = MutualInformation::new_cmi_discrete_mle(
        &[Array1::from(x.clone()), Array1::from(y.clone())],
        &Array1::from(z.clone()),
    )
    .global_value();
    let declared = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(0)
        .global_only();
    assert_close(expected, declared.global_value(), "cmi zero alphabet");
    let built = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(0)
        .build();
    assert_close(expected, built.global_value(), "cmi zero alphabet build");

    let expected = TransferEntropy::new_discrete_mle(
        &Array1::from(x.clone()),
        &Array1::from(y.clone()),
        1,
        1,
        1,
    )
    .global_value();
    let declared = TransferEntropy::te_discrete_mle(&x, &y, 1, 1, 1)
        .with_alphabet(0)
        .global_only();
    assert_close(expected, declared.global_value(), "te zero alphabet");
    let built = TransferEntropy::te_discrete_mle(&x, &y, 1, 1, 1)
        .with_alphabet(0)
        .build();
    assert_close(expected, built.global_value(), "te zero alphabet build");

    let expected = TransferEntropy::new_cte_discrete_mle(
        &Array1::from(x.clone()),
        &Array1::from(y.clone()),
        &Array1::from(z.clone()),
        1,
        1,
        1,
        1,
    )
    .global_value();
    let declared = TransferEntropy::cte_discrete_mle(&x, &y, &z, 1, 1, 1, 1)
        .with_alphabet(0)
        .global_only();
    assert_close(expected, declared.global_value(), "cte zero alphabet");
    let built = TransferEntropy::cte_discrete_mle(&x, &y, &z, 1, 1, 1, 1)
        .with_alphabet(0)
        .build();
    assert_close(expected, built.global_value(), "cte zero alphabet build");
}

/// Declaring an alphabet larger than the observed support must not change
/// entropy values or local-value parity for the `.build()` terminals.
#[test]
fn declared_alphabet_larger_than_support_preserves_values_and_locals() {
    let states = 4i32;
    let observed = 3i32;
    let n = 300;
    let x = codes(n, observed, 631);
    let y = codes(n, observed, 632);
    let z = codes(n, observed, 633);
    let declared = (states + 8) as usize;

    // MI
    let generic =
        MutualInformation::new_discrete_mle(&[Array1::from(x.clone()), Array1::from(y.clone())]);
    let expected = generic.global_value();
    let known = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(declared)
        .global_only();
    assert_close(expected, known.global_value(), "mi larger alphabet global");
    let built = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(declared)
        .build();
    assert_close(expected, built.global_value(), "mi larger alphabet build");
    let generic_local = generic.local_values();
    let built_local = built.local_values();
    assert_eq!(generic_local.len(), built_local.len());
    for (a, b) in generic_local.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }

    // CMI
    let generic = MutualInformation::new_cmi_discrete_mle(
        &[Array1::from(x.clone()), Array1::from(y.clone())],
        &Array1::from(z.clone()),
    );
    let expected = generic.global_value();
    let known = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(declared)
        .global_only();
    assert_close(expected, known.global_value(), "cmi larger alphabet global");
    let built = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(declared)
        .build();
    assert_close(expected, built.global_value(), "cmi larger alphabet build");
    let generic_local = generic.local_values();
    let built_local = built.local_values();
    assert_eq!(generic_local.len(), built_local.len());
    for (a, b) in generic_local.iter().zip(built_local.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }
}

/// Valid boundary codes (`0` and `alphabet - 1`, including a single-state
/// alphabet) must pass validation and stay on the dense path, matching the
/// generic constructors for both global-only and local-capable terminals.
#[rstest]
fn declared_alphabet_boundary_codes_match_generic(#[values(1, 2, 4, 17)] alphabet: usize) {
    let n = 100;
    let top = alphabet as i32 - 1;
    let boundary = |seed: u64| -> Vec<i32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n)
            .map(|i| match i % 3 {
                0 => 0,
                1 => top,
                _ => rng.gen_range(0..alphabet as i32),
            })
            .collect()
    };
    let x = boundary(701);
    let y = boundary(702);
    let z = boundary(703);

    // MI
    let generic =
        MutualInformation::new_discrete_mle(&[Array1::from(x.clone()), Array1::from(y.clone())]);
    let expected = generic.global_value();
    let known = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(alphabet)
        .global_only()
        .global_value();
    let built = MutualInformation::mi_discrete_mle(&[&x, &y])
        .with_alphabet(alphabet)
        .build();
    assert_close(expected, known, "mi boundary global");
    assert_close(expected, built.global_value(), "mi boundary build");
    for (a, b) in generic
        .local_values()
        .iter()
        .zip(built.local_values().iter())
    {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }

    // CMI
    let generic = MutualInformation::new_cmi_discrete_mle(
        &[Array1::from(x.clone()), Array1::from(y.clone())],
        &Array1::from(z.clone()),
    );
    let expected = generic.global_value();
    let known = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(alphabet)
        .global_only()
        .global_value();
    let built = MutualInformation::cmi_discrete_mle(&[&x, &y], &z)
        .with_alphabet(alphabet)
        .build();
    assert_close(expected, known, "cmi boundary global");
    assert_close(expected, built.global_value(), "cmi boundary build");
    for (a, b) in generic
        .local_values()
        .iter()
        .zip(built.local_values().iter())
    {
        assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 1e-8);
    }
}
