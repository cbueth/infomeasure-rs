// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Borrowed-slice and support/counts global-only construction for the discrete
//! entropy estimators, plus the global/local access contract.

use std::collections::BTreeMap;

use approx::assert_relative_eq;
use infomeasure::estimators::approaches::discrete::DiscreteCounts;
use infomeasure::estimators::approaches::discrete::DiscreteCountsError;
use infomeasure::estimators::approaches::discrete::ansb::AnsbEntropy;
use infomeasure::estimators::approaches::discrete::bayes::{AlphaParam, BayesEntropy};
use infomeasure::estimators::approaches::discrete::bonachela::BonachelaEntropy;
use infomeasure::estimators::approaches::discrete::chao_shen::ChaoShenEntropy;
use infomeasure::estimators::approaches::discrete::chao_wang_jost::ChaoWangJostEntropy;
use infomeasure::estimators::approaches::discrete::grassberger::GrassbergerEntropy;
use infomeasure::estimators::approaches::discrete::miller_madow::MillerMadowEntropy;
use infomeasure::estimators::approaches::discrete::mle::DiscreteEntropy;
use infomeasure::estimators::approaches::discrete::nsb::NsbEntropy;
use infomeasure::estimators::approaches::discrete::shrink::ShrinkEntropy;
use infomeasure::estimators::approaches::discrete::zhang::ZhangEntropy;
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::{
    CrossEntropy, GlobalValue, LocalValues, OptionalLocalValues,
};
use ndarray::Array1;
use rstest::rstest;

fn assert_same_tol(a: f64, b: f64, ctx: &str, tol: f64) {
    if a.is_nan() || b.is_nan() {
        assert!(a.is_nan() && b.is_nan(), "{ctx}: {a} vs {b}");
        return;
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    assert!(
        (a - b).abs() <= tol * scale,
        "{ctx}: {a} vs {b} (tol {tol})"
    );
}

fn assert_same(a: f64, b: f64, ctx: &str) {
    assert_same_tol(a, b, ctx, 1e-12);
}

fn sample_datasets() -> Vec<(&'static str, Vec<i32>)> {
    vec![
        // Negative, sparse labels with a wide range.
        ("negative_sparse", vec![-5, 7, 100_000, -5, 3, 7, 7]),
        ("constant", vec![4, 4, 4, 4, 4]),
        ("single", vec![-1]),
        ("binary_unbalanced", vec![0, 1, 1, 1, 0, 1]),
        ("empty", vec![]),
    ]
}

fn counts_from_data(data: &[i32]) -> DiscreteCounts {
    let mut map = BTreeMap::new();
    for &v in data {
        *map.entry(v).or_insert(0usize) += 1;
    }
    let labels: Vec<i32> = map.keys().copied().collect();
    let counts: Vec<usize> = map.values().copied().collect();
    DiscreteCounts::try_new(&labels, &counts).unwrap()
}

fn assert_global_only<T: OptionalLocalValues>(est: &T, ctx: &str) {
    assert!(!est.supports_local(), "{ctx}: supports_local must be false");
    assert!(
        est.local_values_opt().is_err(),
        "{ctx}: local_values_opt must return an error"
    );
}

#[rstest]
fn borrowed_slice_constructors_match_owned(#[values(0, 1, 2, 3, 4)] case: usize) {
    let (name, data) = &sample_datasets()[case];
    let owned_data = || Array1::from(data.clone());

    // MLE
    {
        let owned = DiscreteEntropy::new(owned_data());
        let expected = owned.global_value();
        let borrowed = DiscreteEntropy::from_slice(data);
        assert_same(
            borrowed.global_value(),
            expected,
            &format!("{name} mle slice"),
        );
        assert_global_only(&borrowed, &format!("{name} mle slice"));
        let facade = Entropy::new_discrete_from_slice(data);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} mle facade"),
        );
        assert_global_only(&facade, &format!("{name} mle facade"));
    }

    // Miller-Madow
    {
        let owned = MillerMadowEntropy::new(owned_data());
        let expected = owned.global_value();
        let borrowed = MillerMadowEntropy::from_slice(data);
        assert_same(
            borrowed.global_value(),
            expected,
            &format!("{name} mm slice"),
        );
        assert_global_only(&borrowed, &format!("{name} mm slice"));
        let facade = Entropy::new_miller_madow_from_slice(data);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} mm facade"),
        );
        assert_global_only(&facade, &format!("{name} mm facade"));
    }

    // Shrink
    {
        let owned = ShrinkEntropy::new(owned_data());
        let expected = owned.global_value();
        let borrowed = ShrinkEntropy::from_slice(data);
        assert_same(
            borrowed.global_value(),
            expected,
            &format!("{name} shrink slice"),
        );
        assert_global_only(&borrowed, &format!("{name} shrink slice"));
        let facade = Entropy::new_shrink_from_slice(data);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} shrink facade"),
        );
        assert_global_only(&facade, &format!("{name} shrink facade"));
    }

    // Grassberger
    {
        let owned = GrassbergerEntropy::new(owned_data());
        let expected = owned.global_value();
        let borrowed = GrassbergerEntropy::from_slice(data);
        assert_same(
            borrowed.global_value(),
            expected,
            &format!("{name} grassberger slice"),
        );
        assert_global_only(&borrowed, &format!("{name} grassberger slice"));
        let facade = Entropy::new_grassberger_from_slice(data);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} grassberger facade"),
        );
        assert_global_only(&facade, &format!("{name} grassberger facade"));
    }

    // Zhang
    {
        let owned = ZhangEntropy::new(owned_data());
        let expected = owned.global_value();
        let borrowed = ZhangEntropy::from_slice(data);
        assert_same(
            borrowed.global_value(),
            expected,
            &format!("{name} zhang slice"),
        );
        assert_global_only(&borrowed, &format!("{name} zhang slice"));
        let facade = Entropy::new_zhang_from_slice(data);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} zhang facade"),
        );
        assert_global_only(&facade, &format!("{name} zhang facade"));
    }

    // Bonachela
    {
        let owned = BonachelaEntropy::new(owned_data());
        let expected = owned.global_value();
        let borrowed = BonachelaEntropy::from_slice(data);
        assert_same(
            borrowed.global_value(),
            expected,
            &format!("{name} bonachela slice"),
        );
        assert_global_only(&borrowed, &format!("{name} bonachela slice"));
        let facade = Entropy::new_bonachela_from_slice(data);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} bonachela facade"),
        );
        assert_global_only(&facade, &format!("{name} bonachela facade"));
    }

    // Chao-Shen
    {
        let owned = ChaoShenEntropy::new(owned_data());
        let expected = owned.global_value();
        let borrowed = ChaoShenEntropy::from_slice(data);
        assert_same(
            borrowed.global_value(),
            expected,
            &format!("{name} chao_shen slice"),
        );
        assert_global_only(&borrowed, &format!("{name} chao_shen slice"));
        let facade = Entropy::new_chao_shen_from_slice(data);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} chao_shen facade"),
        );
        assert_global_only(&facade, &format!("{name} chao_shen facade"));
    }

    // Chao-Wang-Jost
    {
        let owned = ChaoWangJostEntropy::new(owned_data());
        let expected = owned.global_value();
        let borrowed = ChaoWangJostEntropy::from_slice(data);
        assert_same(
            borrowed.global_value(),
            expected,
            &format!("{name} cwj slice"),
        );
        assert_global_only(&borrowed, &format!("{name} cwj slice"));
        let facade = Entropy::new_chao_wang_jost_from_slice(data);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} cwj facade"),
        );
        assert_global_only(&facade, &format!("{name} cwj facade"));
    }

    // Bayes: every alpha variant and both K overrides.
    for alpha in [
        AlphaParam::Jeffrey,
        AlphaParam::Laplace,
        AlphaParam::SchGrass,
        AlphaParam::MinMax,
        AlphaParam::Value(0.7),
    ] {
        for k_override in [None, Some(9)] {
            let owned = BayesEntropy::new(owned_data(), alpha.clone(), k_override);
            let expected = owned.global_value();
            let borrowed = BayesEntropy::from_slice(data, alpha.clone(), k_override);
            assert_same(
                borrowed.global_value(),
                expected,
                &format!("{name} bayes slice {alpha:?} k={k_override:?}"),
            );
            assert_global_only(&borrowed, &format!("{name} bayes slice"));
            let facade = Entropy::new_bayes_from_slice(data, alpha.clone(), k_override);
            assert_same(
                facade.global_value(),
                expected,
                &format!("{name} bayes facade"),
            );
            assert_global_only(&facade, &format!("{name} bayes facade"));
        }
    }

    // ANSB: multiple thresholds and K overrides.
    for threshold in [
        0.1,
        AnsbEntropy::DEFAULT_UNDERSAMPLED_THRESHOLD,
        f64::INFINITY,
    ] {
        for k_override in [None, Some(12)] {
            let owned = AnsbEntropy::new(owned_data(), k_override, threshold);
            let expected = owned.global_value();
            let borrowed = AnsbEntropy::from_slice(data, k_override, threshold);
            assert_same(
                borrowed.global_value(),
                expected,
                &format!("{name} ansb slice t={threshold} k={k_override:?}"),
            );
            assert_global_only(&borrowed, &format!("{name} ansb slice"));
            let facade = Entropy::new_ansb_from_slice_with_threshold(data, k_override, threshold);
            assert_same(
                facade.global_value(),
                expected,
                &format!("{name} ansb facade"),
            );
            assert_global_only(&facade, &format!("{name} ansb facade"));
        }
    }
    for k_override in [None, Some(12)] {
        let owned = AnsbEntropy::new(
            owned_data(),
            k_override,
            AnsbEntropy::DEFAULT_UNDERSAMPLED_THRESHOLD,
        );
        let expected = owned.global_value();
        let facade = Entropy::new_ansb_from_slice(data, k_override);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} ansb default threshold facade"),
        );
        assert_global_only(&facade, &format!("{name} ansb default threshold facade"));
    }

    // NSB: both K overrides.
    for k_override in [None, Some(12)] {
        let owned = NsbEntropy::new(owned_data(), k_override);
        let expected = owned.global_value();
        let borrowed = NsbEntropy::from_slice(data, k_override);
        assert_same_tol(
            borrowed.global_value(),
            expected,
            &format!("{name} nsb slice k={k_override:?}"),
            1e-9,
        );
        assert_global_only(&borrowed, &format!("{name} nsb slice"));
        let facade = Entropy::new_nsb_from_slice(data, k_override);
        assert_same_tol(
            facade.global_value(),
            expected,
            &format!("{name} nsb facade"),
            1e-9,
        );
        assert_global_only(&facade, &format!("{name} nsb facade"));
    }
}

#[rstest]
#[case(vec![0, 1, 2, 1, 0, 3, 3, 2, 1, 0], 4)] // valid known alphabet
#[case(vec![0, 2, 2, 0, 2, 0], 10)] // alphabet larger than observed support
#[case(vec![0, 1, 2, 1, 0, 3, 3, 2, 1, 0], 2)] // out-of-range codes -> fallback
#[case(vec![-2, 0, 1, -2, 1], 4)] // negative codes -> fallback
#[case(vec![], 5)] // empty
fn borrowed_alphabet_constructors_match_owned(#[case] data: Vec<i32>, #[case] alphabet: usize) {
    let owned_data = || Array1::from(data.clone());

    macro_rules! check {
        ($owned:expr, $slice_alphabet:expr, $facade_alphabet:expr, $label:expr) => {{
            let owned = $owned;
            let expected = owned.global_value();
            let borrowed = $slice_alphabet;
            assert_same(
                borrowed.global_value(),
                expected,
                &format!("{} from_slice_with_alphabet", $label),
            );
            assert_global_only(&borrowed, &format!("{} from_slice_with_alphabet", $label));
            let facade = $facade_alphabet;
            assert_same(
                facade.global_value(),
                expected,
                &format!("{} facade with alphabet", $label),
            );
            assert_global_only(&facade, &format!("{} facade with alphabet", $label));
        }};
    }

    check!(
        DiscreteEntropy::new(owned_data()),
        DiscreteEntropy::from_slice_with_alphabet(&data, alphabet),
        Entropy::new_discrete_from_slice_with_alphabet(&data, alphabet),
        "mle"
    );
    check!(
        MillerMadowEntropy::new(owned_data()),
        MillerMadowEntropy::from_slice_with_alphabet(&data, alphabet),
        Entropy::new_miller_madow_from_slice_with_alphabet(&data, alphabet),
        "miller_madow"
    );
    check!(
        ShrinkEntropy::new(owned_data()),
        ShrinkEntropy::from_slice_with_alphabet(&data, alphabet),
        Entropy::new_shrink_from_slice_with_alphabet(&data, alphabet),
        "shrink"
    );
    check!(
        GrassbergerEntropy::new(owned_data()),
        GrassbergerEntropy::from_slice_with_alphabet(&data, alphabet),
        Entropy::new_grassberger_from_slice_with_alphabet(&data, alphabet),
        "grassberger"
    );
    check!(
        ZhangEntropy::new(owned_data()),
        ZhangEntropy::from_slice_with_alphabet(&data, alphabet),
        Entropy::new_zhang_from_slice_with_alphabet(&data, alphabet),
        "zhang"
    );
    check!(
        BonachelaEntropy::new(owned_data()),
        BonachelaEntropy::from_slice_with_alphabet(&data, alphabet),
        Entropy::new_bonachela_from_slice_with_alphabet(&data, alphabet),
        "bonachela"
    );
    check!(
        ChaoShenEntropy::new(owned_data()),
        ChaoShenEntropy::from_slice_with_alphabet(&data, alphabet),
        Entropy::new_chao_shen_from_slice_with_alphabet(&data, alphabet),
        "chao_shen"
    );
    check!(
        ChaoWangJostEntropy::new(owned_data()),
        ChaoWangJostEntropy::from_slice_with_alphabet(&data, alphabet),
        Entropy::new_chao_wang_jost_from_slice_with_alphabet(&data, alphabet),
        "chao_wang_jost"
    );

    // Parameterised estimators: Bayes and ANSB.
    for alpha in [
        AlphaParam::Jeffrey,
        AlphaParam::MinMax,
        AlphaParam::Value(0.3),
    ] {
        check!(
            BayesEntropy::new(owned_data(), alpha.clone(), Some(7)),
            BayesEntropy::from_slice_with_alphabet(&data, alphabet, alpha.clone(), Some(7)),
            Entropy::new_bayes_from_slice_with_alphabet(&data, alphabet, alpha, Some(7)),
            "bayes"
        );
    }
    for threshold in [0.5, f64::INFINITY] {
        check!(
            AnsbEntropy::new(owned_data(), Some(6), threshold),
            AnsbEntropy::from_slice_with_alphabet(&data, alphabet, Some(6), threshold),
            Entropy::new_ansb_from_slice_with_alphabet_and_threshold(
                &data,
                alphabet,
                Some(6),
                threshold,
            ),
            "ansb"
        );
    }
    check!(
        AnsbEntropy::new(
            owned_data(),
            None,
            AnsbEntropy::DEFAULT_UNDERSAMPLED_THRESHOLD
        ),
        AnsbEntropy::from_slice_with_alphabet(
            &data,
            alphabet,
            None,
            AnsbEntropy::DEFAULT_UNDERSAMPLED_THRESHOLD
        ),
        Entropy::new_ansb_from_slice_with_alphabet(&data, alphabet, None),
        "ansb default"
    );
    check!(
        NsbEntropy::new(owned_data(), Some(8)),
        NsbEntropy::from_slice_with_alphabet(&data, alphabet, Some(8)),
        Entropy::new_nsb_from_slice_with_alphabet(&data, alphabet, Some(8)),
        "nsb"
    );
}

/// A huge caller-declared alphabet must not trigger an unbounded histogram
/// allocation: both the MLE borrowed constructor and the histogram-based
/// borrowed constructors fall back to the general path before allocating.
#[rstest]
fn borrowed_constructors_guard_huge_alphabet(#[values(0, 1, 2, 3)] case: usize) {
    let alphabets = [usize::MAX, 1usize << 40, 10_000_000, 1 << 20];
    let alphabet = alphabets[case];
    let data = vec![0, 2, 1, 2, 0];
    let owned_data = || Array1::from(data.clone());

    let expected = DiscreteEntropy::new(owned_data()).global_value();
    let mle = DiscreteEntropy::from_slice_with_alphabet(&data, alphabet);
    assert_same(
        mle.global_value(),
        expected,
        &format!("mle huge alphabet {alphabet}"),
    );
    assert_global_only(&mle, &format!("mle huge alphabet {alphabet}"));
    let facade = Entropy::new_discrete_from_slice_with_alphabet(&data, alphabet);
    assert_same(
        facade.global_value(),
        expected,
        &format!("mle facade huge alphabet {alphabet}"),
    );

    // Direct dataset constructor behind the MLE path.
    let dataset =
        infomeasure::estimators::approaches::discrete::discrete_utils::DiscreteDataset::from_borrowed_with_alphabet(
            &data, alphabet,
        );
    assert_eq!(dataset.k, 3);
    assert_eq!(dataset.n, data.len());

    let mm_expected = MillerMadowEntropy::new(owned_data()).global_value();
    let mm = MillerMadowEntropy::from_slice_with_alphabet(&data, alphabet);
    assert_same(
        mm.global_value(),
        mm_expected,
        &format!("miller_madow huge alphabet {alphabet}"),
    );

    let bayes_expected = BayesEntropy::new(owned_data(), AlphaParam::Laplace, None).global_value();
    let bayes = BayesEntropy::from_slice_with_alphabet(&data, alphabet, AlphaParam::Laplace, None);
    assert_same(
        bayes.global_value(),
        bayes_expected,
        &format!("bayes huge alphabet {alphabet}"),
    );

    let nsb_expected = NsbEntropy::new(owned_data(), Some(8)).global_value();
    let nsb = NsbEntropy::from_slice_with_alphabet(&data, alphabet, Some(8));
    assert_same_tol(
        nsb.global_value(),
        nsb_expected,
        &format!("nsb huge alphabet {alphabet}"),
        1e-9,
    );
}

#[rstest]
fn counts_constructors_match_owned(#[values(0, 1, 2, 3)] case: usize) {
    let (name, data) = &sample_datasets()[case];
    let counts = counts_from_data(data);
    let owned_data = || Array1::from(data.clone());

    {
        let owned = DiscreteEntropy::new(owned_data());
        let expected = owned.global_value();
        let est = DiscreteEntropy::from_counts(&counts);
        assert_same(est.global_value(), expected, &format!("{name} mle counts"));
        assert_global_only(&est, &format!("{name} mle counts"));
        let facade = Entropy::new_discrete_from_counts(&counts);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} mle counts facade"),
        );
        assert_global_only(&facade, &format!("{name} mle counts facade"));
    }
    {
        let owned = MillerMadowEntropy::new(owned_data());
        let expected = owned.global_value();
        let est = MillerMadowEntropy::from_counts(&counts);
        assert_same(est.global_value(), expected, &format!("{name} mm counts"));
        assert_global_only(&est, &format!("{name} mm counts"));
        let facade = Entropy::new_miller_madow_from_counts(&counts);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} mm counts facade"),
        );
        assert_global_only(&facade, &format!("{name} mm counts facade"));
    }
    {
        let owned = ShrinkEntropy::new(owned_data());
        let expected = owned.global_value();
        let est = ShrinkEntropy::from_counts(&counts);
        assert_same(
            est.global_value(),
            expected,
            &format!("{name} shrink counts"),
        );
        assert_global_only(&est, &format!("{name} shrink counts"));
        let facade = Entropy::new_shrink_from_counts(&counts);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} shrink counts facade"),
        );
        assert_global_only(&facade, &format!("{name} shrink counts facade"));
    }
    {
        let owned = GrassbergerEntropy::new(owned_data());
        let expected = owned.global_value();
        let est = GrassbergerEntropy::from_counts(&counts);
        assert_same(
            est.global_value(),
            expected,
            &format!("{name} grassberger counts"),
        );
        assert_global_only(&est, &format!("{name} grassberger counts"));
        let facade = Entropy::new_grassberger_from_counts(&counts);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} grassberger counts facade"),
        );
        assert_global_only(&facade, &format!("{name} grassberger counts facade"));
    }
    {
        let owned = ZhangEntropy::new(owned_data());
        let expected = owned.global_value();
        let est = ZhangEntropy::from_counts(&counts);
        assert_same(
            est.global_value(),
            expected,
            &format!("{name} zhang counts"),
        );
        assert_global_only(&est, &format!("{name} zhang counts"));
        let facade = Entropy::new_zhang_from_counts(&counts);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} zhang counts facade"),
        );
        assert_global_only(&facade, &format!("{name} zhang counts facade"));
    }
    {
        let owned = BonachelaEntropy::new(owned_data());
        let expected = owned.global_value();
        let est = BonachelaEntropy::from_counts(&counts);
        assert_same(
            est.global_value(),
            expected,
            &format!("{name} bonachela counts"),
        );
        assert_global_only(&est, &format!("{name} bonachela counts"));
        let facade = Entropy::new_bonachela_from_counts(&counts);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} bonachela counts facade"),
        );
        assert_global_only(&facade, &format!("{name} bonachela counts facade"));
    }
    {
        let owned = ChaoShenEntropy::new(owned_data());
        let expected = owned.global_value();
        let est = ChaoShenEntropy::from_counts(&counts);
        assert_same(
            est.global_value(),
            expected,
            &format!("{name} chao_shen counts"),
        );
        assert_global_only(&est, &format!("{name} chao_shen counts"));
        let facade = Entropy::new_chao_shen_from_counts(&counts);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} chao_shen counts facade"),
        );
        assert_global_only(&facade, &format!("{name} chao_shen counts facade"));
    }
    {
        let owned = ChaoWangJostEntropy::new(owned_data());
        let expected = owned.global_value();
        let est = ChaoWangJostEntropy::from_counts(&counts);
        assert_same(est.global_value(), expected, &format!("{name} cwj counts"));
        assert_global_only(&est, &format!("{name} cwj counts"));
        let facade = Entropy::new_chao_wang_jost_from_counts(&counts);
        assert_same(
            facade.global_value(),
            expected,
            &format!("{name} cwj counts facade"),
        );
        assert_global_only(&facade, &format!("{name} cwj counts facade"));
    }

    for alpha in [
        AlphaParam::Jeffrey,
        AlphaParam::Laplace,
        AlphaParam::SchGrass,
        AlphaParam::MinMax,
        AlphaParam::Value(0.25),
    ] {
        for k_override in [None, Some(5)] {
            let owned = BayesEntropy::new(owned_data(), alpha.clone(), k_override);
            let expected = owned.global_value();
            let est = BayesEntropy::from_counts(&counts, alpha.clone(), k_override);
            assert_same(
                est.global_value(),
                expected,
                &format!("{name} bayes counts {alpha:?} k={k_override:?}"),
            );
            assert_global_only(&est, &format!("{name} bayes counts"));
            let facade = Entropy::new_bayes_from_counts(&counts, alpha.clone(), k_override);
            assert_same(
                facade.global_value(),
                expected,
                &format!("{name} bayes counts facade"),
            );
            assert_global_only(&facade, &format!("{name} bayes counts facade"));
        }
    }

    for threshold in [
        0.1,
        AnsbEntropy::DEFAULT_UNDERSAMPLED_THRESHOLD,
        f64::INFINITY,
    ] {
        for k_override in [None, Some(12)] {
            let owned = AnsbEntropy::new(owned_data(), k_override, threshold);
            let expected = owned.global_value();
            let est = AnsbEntropy::from_counts(&counts, k_override, threshold);
            assert_same(
                est.global_value(),
                expected,
                &format!("{name} ansb counts t={threshold} k={k_override:?}"),
            );
            assert_global_only(&est, &format!("{name} ansb counts"));
            let facade =
                Entropy::new_ansb_from_counts_with_threshold(&counts, k_override, threshold);
            assert_same(
                facade.global_value(),
                expected,
                &format!("{name} ansb counts facade"),
            );
            assert_global_only(&facade, &format!("{name} ansb counts facade"));
        }
    }
    let ansb_default = Entropy::new_ansb_from_counts(&counts, None);
    assert_same(
        ansb_default.global_value(),
        AnsbEntropy::new(
            owned_data(),
            None,
            AnsbEntropy::DEFAULT_UNDERSAMPLED_THRESHOLD,
        )
        .global_value(),
        &format!("{name} ansb counts default threshold"),
    );

    for k_override in [None, Some(7)] {
        let owned = NsbEntropy::new(owned_data(), k_override);
        let expected = owned.global_value();
        let est = NsbEntropy::from_counts(&counts, k_override);
        assert_same_tol(
            est.global_value(),
            expected,
            &format!("{name} nsb counts k={k_override:?}"),
            1e-9,
        );
        assert_global_only(&est, &format!("{name} nsb counts"));
        let facade = Entropy::new_nsb_from_counts(&counts, k_override);
        assert_same_tol(
            facade.global_value(),
            expected,
            &format!("{name} nsb counts facade"),
            1e-9,
        );
        assert_global_only(&facade, &format!("{name} nsb counts facade"));
    }
}

#[rstest]
fn cross_entropy_from_borrowed_and_counts_matches_owned(#[values(0, 1)] disjoint_case: usize) {
    let (p_data, q_data) = if disjoint_case == 0 {
        (vec![-2, -2, 5, 7, 7, 7, 5, -2], vec![-2, 5, 5, 9, 9, -2])
    } else {
        (vec![-3, -3, 1, 1], vec![0, 0, 5, 5])
    };
    let p_counts = counts_from_data(&p_data);
    let q_counts = counts_from_data(&q_data);

    // MLE cross-entropy: owned, borrowed, and counts paths must agree.
    let p_owned = DiscreteEntropy::new(Array1::from(p_data.clone()));
    let q_owned = DiscreteEntropy::new(Array1::from(q_data.clone()));
    let expected = p_owned.cross_entropy(&q_owned);
    let p_slice = DiscreteEntropy::from_slice(&p_data);
    let q_slice = DiscreteEntropy::from_slice(&q_data);
    assert_same(
        p_slice.cross_entropy(&q_slice),
        expected,
        "mle cross_entropy borrowed",
    );
    let p_counts_est = DiscreteEntropy::from_counts(&p_counts);
    let q_counts_est = DiscreteEntropy::from_counts(&q_counts);
    assert_same(
        p_counts_est.cross_entropy(&q_counts_est),
        expected,
        "mle cross_entropy counts",
    );
    assert_global_only(&p_counts_est, "mle counts cross-entropy operand");

    // Miller-Madow cross-entropy.
    let p_owned = MillerMadowEntropy::new(Array1::from(p_data.clone()));
    let q_owned = MillerMadowEntropy::new(Array1::from(q_data.clone()));
    let expected = p_owned.cross_entropy(&q_owned);
    let p_slice = MillerMadowEntropy::from_slice(&p_data);
    let q_slice = MillerMadowEntropy::from_slice(&q_data);
    assert_same(
        p_slice.cross_entropy(&q_slice),
        expected,
        "mm cross_entropy borrowed",
    );
    let p_counts_est = MillerMadowEntropy::from_counts(&p_counts);
    let q_counts_est = MillerMadowEntropy::from_counts(&q_counts);
    assert_same(
        p_counts_est.cross_entropy(&q_counts_est),
        expected,
        "mm cross_entropy counts",
    );

    // Bayes cross-entropy across alpha and K override combinations.
    for alpha in [AlphaParam::Jeffrey, AlphaParam::Laplace, AlphaParam::MinMax] {
        for k_override in [None, Some(7)] {
            let p_owned =
                BayesEntropy::new(Array1::from(p_data.clone()), alpha.clone(), k_override);
            let q_owned =
                BayesEntropy::new(Array1::from(q_data.clone()), alpha.clone(), k_override);
            let expected = p_owned.cross_entropy(&q_owned);
            let p_slice = BayesEntropy::from_slice(&p_data, alpha.clone(), k_override);
            let q_slice = BayesEntropy::from_slice(&q_data, alpha.clone(), k_override);
            assert_same(
                p_slice.cross_entropy(&q_slice),
                expected,
                "bayes cross_entropy borrowed",
            );
            let p_counts_est = BayesEntropy::from_counts(&p_counts, alpha.clone(), k_override);
            let q_counts_est = BayesEntropy::from_counts(&q_counts, alpha.clone(), k_override);
            assert_same(
                p_counts_est.cross_entropy(&q_counts_est),
                expected,
                "bayes cross_entropy counts",
            );
        }
    }

    // Valid known-alphabet path for cross-entropy on non-negative supports,
    // covering all supported discrete cross-entropy estimators.
    if disjoint_case == 1 {
        let p_alpha = vec![0, 0, 1, 2, 2, 1];
        let q_alpha = vec![0, 1, 1, 2, 3];

        let expected = DiscreteEntropy::new(Array1::from(p_alpha.clone()))
            .cross_entropy(&DiscreteEntropy::new(Array1::from(q_alpha.clone())));
        let p_est = DiscreteEntropy::from_slice_with_alphabet(&p_alpha, 4);
        let q_est = DiscreteEntropy::from_slice_with_alphabet(&q_alpha, 4);
        assert_same(
            p_est.cross_entropy(&q_est),
            expected,
            "mle cross_entropy alphabet borrowed",
        );

        let expected = MillerMadowEntropy::new(Array1::from(p_alpha.clone()))
            .cross_entropy(&MillerMadowEntropy::new(Array1::from(q_alpha.clone())));
        let p_est = MillerMadowEntropy::from_slice_with_alphabet(&p_alpha, 4);
        let q_est = MillerMadowEntropy::from_slice_with_alphabet(&q_alpha, 4);
        assert_same(
            p_est.cross_entropy(&q_est),
            expected,
            "miller_madow cross_entropy alphabet borrowed",
        );

        for alpha in [AlphaParam::Jeffrey, AlphaParam::Laplace] {
            for k_override in [None, Some(5)] {
                let expected =
                    BayesEntropy::new(Array1::from(p_alpha.clone()), alpha.clone(), k_override)
                        .cross_entropy(&BayesEntropy::new(
                            Array1::from(q_alpha.clone()),
                            alpha.clone(),
                            k_override,
                        ));
                let p_est =
                    BayesEntropy::from_slice_with_alphabet(&p_alpha, 4, alpha.clone(), k_override);
                let q_est =
                    BayesEntropy::from_slice_with_alphabet(&q_alpha, 4, alpha.clone(), k_override);
                assert_same(
                    p_est.cross_entropy(&q_est),
                    expected,
                    "bayes cross_entropy alphabet borrowed",
                );
            }
        }
    }
}

#[test]
fn discrete_counts_validation_errors() {
    assert_eq!(
        DiscreteCounts::try_new(&[1, 2], &[3]).unwrap_err(),
        DiscreteCountsError::LengthMismatch {
            labels: 2,
            counts: 1
        }
    );
    assert_eq!(
        DiscreteCounts::try_new(&[], &[]).unwrap_err(),
        DiscreteCountsError::Empty
    );
    assert_eq!(
        DiscreteCounts::try_new(&[1, 2], &[3, 0]).unwrap_err(),
        DiscreteCountsError::ZeroCount { index: 1 }
    );
    assert_eq!(
        DiscreteCounts::try_new(&[1, 1], &[3, 2]).unwrap_err(),
        DiscreteCountsError::DuplicateLabel { label: 1 }
    );
    assert_eq!(
        DiscreteCounts::try_new(&[0, 1], &[usize::MAX, 1]).unwrap_err(),
        DiscreteCountsError::TotalOverflow
    );
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        DiscreteCounts::try_new(&[0, 1], &[i64::MAX as usize, 1]).unwrap_err(),
        DiscreteCountsError::TotalOverflow
    );

    // Error display is non-empty for every variant.
    for err in [
        DiscreteCountsError::LengthMismatch {
            labels: 2,
            counts: 1,
        },
        DiscreteCountsError::Empty,
        DiscreteCountsError::ZeroCount { index: 0 },
        DiscreteCountsError::DuplicateLabel { label: 3 },
        DiscreteCountsError::TotalOverflow,
    ] {
        assert!(!err.to_string().is_empty());
    }
}

#[test]
fn discrete_counts_accessors() {
    let counts = DiscreteCounts::try_new(&[-7, 42, 1_000], &[2, 5, 1]).unwrap();
    assert_eq!(counts.labels(), &[-7, 42, 1_000]);
    assert_eq!(counts.counts(), &[2, 5, 1]);
    assert_eq!(counts.len(), 3);
    assert!(!counts.is_empty());
    assert_eq!(counts.total(), 8);
    assert_eq!(counts.clone(), counts);

    let owned = DiscreteCounts::try_from_vec(vec![-7, 42, 1_000], vec![2, 5, 1]).unwrap();
    assert_eq!(owned, counts);
    assert_eq!(
        DiscreteCounts::try_from_vec(vec![1, 1], vec![2, 2]).unwrap_err(),
        DiscreteCountsError::DuplicateLabel { label: 1 }
    );
    assert_eq!(
        DiscreteCounts::try_from_vec(vec![1, 2], vec![2]).unwrap_err(),
        DiscreteCountsError::LengthMismatch {
            labels: 2,
            counts: 1
        }
    );
}

#[test]
fn global_local_contract_is_order_independent() {
    let data = vec![-3, 1, 1, 4, 4, 4, 9, -3];
    let arr = Array1::from(data.clone());

    // Owned local-capable estimators keep their local behaviour regardless of
    // whether global or local values are requested first.
    let owned_mle = DiscreteEntropy::new(arr.clone());
    let h_before = owned_mle.global_value();
    assert!(owned_mle.supports_local());
    let locals_first = owned_mle.local_values_opt().unwrap();
    let h_after = owned_mle.global_value();
    let locals_after = owned_mle.local_values_opt().unwrap();
    assert_same(h_before, h_after, "owned mle global order");
    assert_eq!(locals_first, locals_after);
    assert_eq!(locals_first, owned_mle.local_values());
    assert_relative_eq!(
        locals_first.mean().unwrap(),
        h_before,
        epsilon = 1e-12,
        max_relative = 1e-12
    );

    let owned_mm = MillerMadowEntropy::new(arr.clone());
    assert!(owned_mm.supports_local());
    assert_eq!(
        owned_mm.local_values_opt().unwrap(),
        owned_mm.local_values()
    );
    let owned_shrink = ShrinkEntropy::new(arr.clone());
    assert!(owned_shrink.supports_local());
    let owned_g = GrassbergerEntropy::new(arr.clone());
    assert!(owned_g.supports_local());
    let owned_z = ZhangEntropy::new(arr);
    assert!(owned_z.supports_local());

    // Borrowed/counts local-capable estimators are global-only in any order.
    let counts = counts_from_data(&data);
    let borrowed_mle = DiscreteEntropy::from_slice(&data);
    let expected = owned_mle.global_value();
    assert!(!borrowed_mle.supports_local());
    let first_local = borrowed_mle.local_values_opt();
    assert!(first_local.is_err());
    let after_local = borrowed_mle.global_value();
    assert_same(after_local, expected, "borrowed global after local error");
    assert!(borrowed_mle.local_values_opt().is_err());
    assert_same(
        borrowed_mle.global_value(),
        expected,
        "borrowed global repeat",
    );

    let counts_mle = DiscreteEntropy::from_counts(&counts);
    assert!(!counts_mle.supports_local());
    assert!(counts_mle.local_values_opt().is_err());
    assert_same(
        counts_mle.global_value(),
        expected,
        "counts global after error",
    );
    assert!(counts_mle.local_values_opt().is_err());

    // Inherently global-only owned estimators keep returning Err around global
    // value access.
    let bonachela = BonachelaEntropy::new(Array1::from(data.clone()));
    let h1 = bonachela.global_value();
    assert_global_only(&bonachela, "owned bonachela");
    assert_same(bonachela.global_value(), h1, "owned bonachela repeat");
    let bayes = BayesEntropy::new(Array1::from(data.clone()), AlphaParam::Laplace, None);
    let h1 = bayes.global_value();
    assert_global_only(&bayes, "owned bayes");
    assert_same(bayes.global_value(), h1, "owned bayes repeat");
    let ansb = AnsbEntropy::new(
        Array1::from(data),
        None,
        AnsbEntropy::DEFAULT_UNDERSAMPLED_THRESHOLD,
    );
    let h1 = ansb.global_value();
    assert_global_only(&ansb, "owned ansb");
    assert_same(ansb.global_value(), h1, "owned ansb repeat");
}

fn assert_local_values_panics<F, T>(f: F, ctx: &str)
where
    F: FnOnce() -> T,
{
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    let payload = match result {
        Ok(_) => panic!("{ctx}: direct local_values() should have panicked"),
        Err(payload) => payload,
    };
    let msg = payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default();
    assert!(
        msg.contains("local values are unavailable"),
        "{ctx}: unexpected panic message {msg:?}"
    );
}

#[test]
fn direct_local_values_is_explicitly_unavailable_for_borrowed_and_counts() {
    let data = vec![-3, 1, 1, 4, 4, 4, 1];
    let counts = counts_from_data(&data);
    let arr = || Array1::from(data.clone());

    // Local-capable owned constructors still return locals.
    let owned = DiscreteEntropy::new(arr());
    assert_eq!(owned.local_values().len(), data.len());
    assert_relative_eq!(
        owned.global_from_local(),
        owned.global_value(),
        epsilon = 1e-12,
        max_relative = 1e-12
    );

    // Borrowed/counts direct LocalValues calls fail loudly instead of returning
    // an empty placeholder array (including via global_from_local).
    assert_local_values_panics(
        || DiscreteEntropy::from_slice(&data).local_values(),
        "mle borrowed local_values",
    );
    assert_local_values_panics(
        || DiscreteEntropy::from_counts(&counts).local_values(),
        "mle counts local_values",
    );
    assert_local_values_panics(
        || DiscreteEntropy::from_slice(&data).global_from_local(),
        "mle borrowed global_from_local",
    );
    assert_local_values_panics(
        || DiscreteEntropy::from_counts(&counts).global_from_local(),
        "mle counts global_from_local",
    );
    assert_local_values_panics(
        || MillerMadowEntropy::from_slice(&data).local_values(),
        "miller_madow borrowed local_values",
    );
    assert_local_values_panics(
        || ShrinkEntropy::from_counts(&counts).local_values(),
        "shrink counts local_values",
    );
    assert_local_values_panics(
        || GrassbergerEntropy::from_slice(&data).local_values(),
        "grassberger borrowed local_values",
    );
    assert_local_values_panics(
        || ZhangEntropy::from_counts(&counts).local_values(),
        "zhang counts local_values",
    );
    // Inherently global-only estimators also fail loudly when constructed from
    // borrowed/counts inputs.
    assert_local_values_panics(
        || BonachelaEntropy::from_slice(&data).local_values(),
        "bonachela borrowed local_values",
    );
    assert_local_values_panics(
        || BayesEntropy::from_counts(&counts, AlphaParam::Laplace, None).local_values(),
        "bayes counts local_values",
    );

    // Owned inherently global-only constructors preserve their legacy empty
    // local_values() array so existing behaviour is unchanged.
    let bonachela = BonachelaEntropy::new(arr());
    assert_eq!(bonachela.local_values().len(), 0);
    assert!(!bonachela.supports_local());
    assert!(bonachela.local_values_opt().is_err());
}
