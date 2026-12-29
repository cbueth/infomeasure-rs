// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "expfam-runtime")]

use infomeasure::estimators::approaches::expfam::{ExpfamError, WorkerPolicy};
use ndarray::{Array2, ArrayView2};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand_distr::{Distribution, Normal};

pub const WORKER_POLICIES: [WorkerPolicy; 4] = [
    WorkerPolicy::Default,
    WorkerPolicy::Serial,
    WorkerPolicy::Threads(1),
    WorkerPolicy::Threads(2),
];

pub fn views(blocks: &[Array2<f64>]) -> Vec<ArrayView2<'_, f64>> {
    blocks.iter().map(|block| block.view()).collect()
}

pub fn pre_noise_blocks_with_rng(
    blocks: &[&Array2<f64>],
    rng: &mut SmallRng,
    normal: &Normal<f64>,
) -> Vec<Array2<f64>> {
    blocks
        .iter()
        .map(|block| {
            Array2::from_shape_fn(block.raw_dim(), |(row, col)| {
                block[[row, col]] + normal.sample(rng)
            })
        })
        .collect()
}

pub fn pre_noise_blocks(blocks: &[&Array2<f64>], level: f64, seed: u64) -> Vec<Array2<f64>> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, level).unwrap();
    pre_noise_blocks_with_rng(blocks, &mut rng, &normal)
}

pub fn assert_policy_and_alt_bits_equal<C, F>(primary: &C, alternate: &C, mut run: F)
where
    F: FnMut(&C, WorkerPolicy) -> f64,
{
    let baseline = run(primary, WORKER_POLICIES[0]).to_bits();
    for policy in WORKER_POLICIES {
        assert_eq!(
            run(primary, policy).to_bits(),
            baseline,
            "primary config changed under {policy:?}"
        );
        assert_eq!(
            run(alternate, policy).to_bits(),
            baseline,
            "alternate config changed under {policy:?}"
        );
    }
}

pub fn assert_noise_overflow<C, F>(label: &str, mut make_config: impl FnMut(u64) -> C, mut run: F)
where
    F: FnMut(&C) -> Result<f64, ExpfamError>,
{
    let mut saw_overflow = false;
    for seed in 0..128u64 {
        let config = make_config(seed);
        match run(&config) {
            Err(ExpfamError::NonFiniteInput { .. }) => {
                saw_overflow = true;
                break;
            }
            Ok(_) => {}
            Err(other) => panic!("{label}: unexpected noise overflow error: {other:?}"),
        }
    }
    assert!(
        saw_overflow,
        "{label}: expected post-noise overflow to be rejected"
    );
}

pub struct NoiseVariants<'a, C> {
    pub default: &'a C,
    pub zero: [&'a C; 2],
    pub seeded: &'a C,
    pub other_seed: &'a C,
    pub unseeded: &'a C,
}

pub fn assert_seeded_noise_contract<C, F, P>(
    label: &str,
    variants: &NoiseVariants<'_, C>,
    mut run: F,
    mut run_pre_noised: P,
) -> f64
where
    F: FnMut(&C) -> f64,
    P: FnMut() -> f64,
{
    let default = run(variants.default);
    for zero in variants.zero {
        assert_eq!(
            run(zero).to_bits(),
            default.to_bits(),
            "{label}: zero noise changed the estimate"
        );
    }
    let pre_noised = run_pre_noised();
    assert_eq!(
        run(variants.seeded).to_bits(),
        pre_noised.to_bits(),
        "{label}: seeded noise must match explicit pre-noise"
    );
    assert_eq!(
        run(variants.seeded).to_bits(),
        pre_noised.to_bits(),
        "{label}: seeded noise must be reproducible"
    );
    assert_ne!(
        run(variants.other_seed).to_bits(),
        pre_noised.to_bits(),
        "{label}: a different seed must change the realization"
    );
    assert_ne!(
        pre_noised.to_bits(),
        default.to_bits(),
        "{label}: positive noise must change the estimate"
    );
    assert!(
        run(variants.unseeded).is_finite(),
        "{label}: unseeded native noise must remain finite"
    );
    pre_noised
}
