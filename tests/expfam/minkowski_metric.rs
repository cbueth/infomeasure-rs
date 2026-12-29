// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Metric-aware (`minkowski_p`) tests for the exponential-family estimators.
//!
//! The Rényi/Tsallis functions have no Python `minkowski_p` parameter yet, so
//! their metric path is checked against an independent brute-force
//! implementation of the shared exponential-family formula (radius powers,
//! ball volume, entropy combinations) and against the KL/KSG Python-compatible
//! metric semantics. KL and KSG also have dedicated Python parity cases.

#![allow(clippy::too_many_arguments)]

use approx::assert_abs_diff_eq;
use ndarray::{Array2, Axis, array, concatenate};
use statrs::function::gamma::{digamma, gamma};

use infomeasure::estimators::KsgType;
use infomeasure::estimators::approaches::common_nd::MinkowskiP;
use infomeasure::estimators::approaches::expfam::kozachenko_leonenko::{
    KozachenkoLeonenkoConditionalMutualInformation, KozachenkoLeonenkoConditionalTransferEntropy,
    KozachenkoLeonenkoEntropy, KozachenkoLeonenkoMutualInformation2,
    KozachenkoLeonenkoTransferEntropy,
};
use infomeasure::estimators::approaches::expfam::ksg::{
    KsgConditionalMutualInformation, KsgConditionalTransferEntropy, KsgMutualInformation2,
    KsgTransferEntropy,
};
use infomeasure::estimators::approaches::expfam::renyi::{
    RenyiConditionalMutualInformation, RenyiConditionalTransferEntropy, RenyiEntropy,
    RenyiMutualInformation2, RenyiTransferEntropy,
};
use infomeasure::estimators::approaches::expfam::tsallis::{
    TsallisConditionalMutualInformation, TsallisConditionalTransferEntropy, TsallisEntropy,
    TsallisMutualInformation2, TsallisTransferEntropy,
};
use infomeasure::estimators::traits::{CrossEntropy, GlobalValue};
use infomeasure::estimators::utils::te_slicing::{cte_observations_const, te_observations_const};
use rand::prelude::*;
use rand_distr::Normal;
use validation::python;

const METRICS: [f64; 5] = [1.0, 1.5, 2.0, 3.0, f64::INFINITY];

type Row = Vec<f64>;

fn rows(data: &Array2<f64>) -> Vec<Row> {
    data.rows().into_iter().map(|r| r.to_vec()).collect()
}

fn concat_rows(parts: &[&Array2<f64>]) -> Vec<Row> {
    let n = parts[0].nrows();
    (0..n)
        .map(|i| {
            let mut row = Vec::new();
            for part in parts {
                row.extend(part.row(i).iter().copied());
            }
            row
        })
        .collect()
}

fn lp_powered(a: &[f64], b: &[f64], p: f64) -> f64 {
    if p.is_infinite() {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    } else {
        a.iter().zip(b).map(|(x, y)| (x - y).abs().powf(p)).sum()
    }
}

fn lp_distance(a: &[f64], b: &[f64], p: f64) -> f64 {
    let powered = lp_powered(a, b, p);
    if p.is_infinite() {
        powered
    } else {
        powered.powf(1.0 / p)
    }
}

fn ball_volume(dim: usize, p: f64, r: f64) -> f64 {
    if p.is_infinite() {
        (2.0 * r).powi(dim as i32)
    } else if p == 2.0 {
        let m = dim as f64;
        std::f64::consts::PI.powf(m / 2.0) * r.powf(m) / gamma(m / 2.0 + 1.0)
    } else {
        let m = dim as f64;
        (2.0 * r * gamma(1.0 + 1.0 / p)).powf(m) / gamma(1.0 + m / p)
    }
}

fn kth_self_radii(points: &[Row], k: usize, p: f64) -> Vec<f64> {
    points
        .iter()
        .enumerate()
        .map(|(i, point)| {
            let mut dists: Vec<f64> = points
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, other)| lp_distance(point, other, p))
                .collect();
            dists.sort_by(|a, b| a.total_cmp(b));
            dists[k - 1]
        })
        .collect()
}

fn kth_cross_radii(query: &[Row], reference: &[Row], k: usize, p: f64) -> Vec<f64> {
    query
        .iter()
        .map(|point| {
            let mut dists: Vec<f64> = reference
                .iter()
                .map(|other| lp_distance(point, other, p))
                .collect();
            dists.sort_by(|a, b| a.total_cmp(b));
            dists[k - 1]
        })
        .collect()
}

fn zero_radius_counts_coincident(p: f64) -> bool {
    p.is_finite() && p >= 2.0 && p.fract() == 0.0
}

/// Count points inside the Python/KSG semantics ball: for non-Chebyshev
/// metrics Type-I strictness is `r = nextafter(eps, -inf)` in the powered
/// space (`sum |diff|^p <= r^p`), while Type-II is inclusive at `eps`.
fn count_python_ball(points: &[Row], query: &Row, eps: f64, p: f64, exclusive: bool) -> usize {
    if exclusive && eps == 0.0 && zero_radius_counts_coincident(p) {
        return points
            .iter()
            .filter(|other| lp_powered(query, other, p) == 0.0)
            .count();
    }
    if exclusive && eps <= 0.0 {
        return 0;
    }
    if p.is_infinite() {
        return points
            .iter()
            .filter(|other| {
                let d = lp_powered(query, other, p);
                if exclusive { d < eps } else { d <= eps }
            })
            .count();
    }
    let radius = if exclusive && eps.is_finite() {
        eps.next_down()
    } else {
        eps
    };
    let powered_eps = radius.powf(p);
    points
        .iter()
        .filter(|other| lp_powered(query, other, p) <= powered_eps)
        .count()
}

fn gaussian_data(n: usize, dims: usize, seed: u64) -> Array2<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    Array2::from_shape_fn((n, dims), |_| normal.sample(&mut rng))
}

fn kl_oracle<const D: usize>(
    data: &Array2<f64>,
    k: usize,
    ksg_type: KsgType,
    p: f64,
    base: f64,
) -> Vec<f64> {
    let points = rows(data);
    let n_f = points.len() as f64;
    let radii = kth_self_radii(&points, k, p);
    let c_d = ball_volume(D, p, 0.5);
    let mut psi_k = digamma(k as f64);
    if ksg_type == KsgType::Type2 {
        psi_k -= 1.0 / k as f64;
    }
    let a_const = -psi_k + digamma(n_f) + c_d.ln();
    radii
        .into_iter()
        .map(|r| {
            if r > 0.0 {
                (a_const + (D as f64) * (2.0 * r).ln()) / base.ln()
            } else {
                0.0
            }
        })
        .collect()
}

fn kl_cross_oracle<const D: usize>(
    p_data: &Array2<f64>,
    q_data: &Array2<f64>,
    k: usize,
    ksg_type: KsgType,
    p: f64,
    base: f64,
) -> f64 {
    let p_rows = rows(p_data);
    let q_rows = rows(q_data);
    let radii = kth_cross_radii(&p_rows, &q_rows, k, p);
    let c_d = ball_volume(D, p, 0.5);
    let mut psi_k = digamma(k as f64);
    if ksg_type == KsgType::Type2 {
        psi_k -= 1.0 / k as f64;
    }
    let mut sum = 0.0;
    for r in radii {
        if r > 0.0 {
            sum += (2.0 * r).ln();
        }
    }
    let hx =
        -psi_k + digamma(q_rows.len() as f64) + c_d.ln() + (D as f64) * sum / p_rows.len() as f64;
    hx / base.ln()
}

fn expfam_entropy_oracle(
    data: &Array2<f64>,
    k: usize,
    alpha: f64,
    p: f64,
    renyi: bool,
    base: f64,
) -> f64 {
    if data.nrows() == 0 {
        return 0.0;
    }
    let dim = data.ncols();
    let points = rows(data);
    let radii = kth_self_radii(&points, k, p);
    let v_m = ball_volume(dim, p, 1.0);
    let n = points.len() as f64;
    let n_eff = n - 1.0;
    let ln_base = base.ln();

    if alpha == 1.0 {
        let c = n_eff * (-digamma(k as f64)).exp() * v_m;
        let mut acc = 0.0;
        let mut cnt = 0;
        for r in radii {
            let zeta = c * r.powi(dim as i32);
            if zeta > 0.0 {
                acc += zeta.ln();
                cnt += 1;
            }
        }
        if cnt == 0 {
            return 0.0;
        }
        return acc / (ln_base * n);
    }
    if alpha == k as f64 + 1.0 {
        return 0.0;
    }
    let c_k = (gamma(k as f64) / gamma(k as f64 + 1.0 - alpha)).powf(1.0 / (1.0 - alpha));
    let prefactor = (n_eff * c_k * v_m).powf(1.0 - alpha);
    let mut sum_term = 0.0;
    for r in radii {
        if r > 0.0 {
            sum_term += r.powi(dim as i32).powf(1.0 - alpha);
        }
    }
    let i_q = prefactor * sum_term / n;
    if i_q == 0.0 {
        return 0.0;
    }
    if renyi {
        i_q.ln() / ((1.0 - alpha) * ln_base)
    } else {
        (i_q - 1.0) / (1.0 - alpha)
    }
}

fn expfam_cross_oracle(
    p_data: &Array2<f64>,
    q_data: &Array2<f64>,
    k: usize,
    alpha: f64,
    p: f64,
    renyi: bool,
    base: f64,
) -> f64 {
    let dim = p_data.ncols();
    let p_rows = rows(p_data);
    let q_rows = rows(q_data);
    let radii = kth_cross_radii(&p_rows, &q_rows, k, p);
    let v_m = ball_volume(dim, p, 1.0);
    let n_ref = q_rows.len() as f64;
    let n_query = p_rows.len() as f64;
    let ln_base = base.ln();

    if alpha == 1.0 {
        let c = n_ref * (-digamma(k as f64)).exp() * v_m;
        let mut acc = 0.0;
        let mut cnt = 0;
        for r in radii {
            let zeta = c * r.powi(dim as i32);
            if zeta > 0.0 {
                acc += zeta.ln() / ln_base;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return 0.0;
        }
        return acc / n_query;
    }
    if alpha == k as f64 + 1.0 {
        return 0.0;
    }
    let c_k = (gamma(k as f64) / gamma(k as f64 + 1.0 - alpha)).powf(1.0 / (1.0 - alpha));
    let prefactor = (n_ref * c_k * v_m).powf(1.0 - alpha);
    let mut sum_term = 0.0;
    for r in radii {
        if r > 0.0 {
            sum_term += r.powi(dim as i32).powf(1.0 - alpha);
        }
    }
    let i_q = prefactor * sum_term / n_query;
    if i_q == 0.0 {
        return 0.0;
    }
    if renyi {
        (i_q.ln() / ln_base) / (1.0 - alpha)
    } else {
        (i_q - 1.0) / (1.0 - alpha)
    }
}

fn ksg_mi_oracle(
    x: &Array2<f64>,
    y: &Array2<f64>,
    k: usize,
    ksg_type: KsgType,
    p: f64,
    base: f64,
) -> f64 {
    let x_rows = rows(x);
    let y_rows = rows(y);
    let joint = concat_rows(&[x, y]);
    let n = x_rows.len();
    let eps = kth_self_radii(&joint, k, p);
    let ln_base = base.ln();
    let mut total = 0.0;
    let count = |rows: &[Row], i: usize, eps_i: f64, exclusive: bool| -> usize {
        let raw = count_python_ball(rows, &rows[i], eps_i, p, exclusive);
        if exclusive { raw - 1 } else { raw }
    };
    for (i, &eps_i) in eps.iter().enumerate().take(n) {
        let (cx, cy) = if ksg_type == KsgType::Type1 {
            if eps_i > 0.0 {
                (
                    count(&x_rows, i, eps_i, true),
                    count(&y_rows, i, eps_i, true),
                )
            } else if eps_i == 0.0 && zero_radius_counts_coincident(p) {
                (count(&x_rows, i, 0.0, false), count(&y_rows, i, 0.0, false))
            } else {
                (0, 0)
            }
        } else {
            (
                count(&x_rows, i, eps_i, false),
                count(&y_rows, i, eps_i, false),
            )
        };
        let local = if ksg_type == KsgType::Type1 {
            digamma(k as f64) - digamma(cx as f64 + 1.0) - digamma(cy as f64 + 1.0)
                + digamma(n as f64)
        } else {
            digamma(k as f64) - 1.0 / k as f64 - digamma(cx as f64) - digamma(cy as f64)
                + digamma(n as f64)
        };
        total += local / ln_base;
    }
    total / n as f64
}

fn ksg_cmi_oracle(
    x: &Array2<f64>,
    y: &Array2<f64>,
    z: &Array2<f64>,
    k: usize,
    ksg_type: KsgType,
    p: f64,
    base: f64,
) -> f64 {
    let x_rows = rows(x);
    let z_rows = rows(z);
    let xz_rows = concat_rows(&[x, z]);
    let yz_rows = concat_rows(&[y, z]);
    let joint = concat_rows(&[x, y, z]);
    let n = x_rows.len();
    let eps = kth_self_radii(&joint, k, p);
    let ln_base = base.ln();
    let mut total = 0.0;
    for (i, &eps_i) in eps.iter().enumerate().take(n) {
        if ksg_type == KsgType::Type1 {
            let (cxz, cyz, cz) = if eps_i > 0.0 {
                (
                    count_python_ball(&xz_rows, &xz_rows[i], eps_i, p, true) - 1,
                    count_python_ball(&yz_rows, &yz_rows[i], eps_i, p, true) - 1,
                    count_python_ball(&z_rows, &z_rows[i], eps_i, p, true) - 1,
                )
            } else if eps_i == 0.0 && zero_radius_counts_coincident(p) {
                (
                    count_python_ball(&xz_rows, &xz_rows[i], 0.0, p, false),
                    count_python_ball(&yz_rows, &yz_rows[i], 0.0, p, false),
                    count_python_ball(&z_rows, &z_rows[i], 0.0, p, false),
                )
            } else {
                (0, 0, 0)
            };
            let local = digamma(k as f64) + digamma(cz as f64 + 1.0)
                - digamma(cxz as f64 + 1.0)
                - digamma(cyz as f64 + 1.0);
            total += local / ln_base;
        } else {
            let cxz = count_python_ball(&xz_rows, &xz_rows[i], eps_i, p, false);
            let cyz = count_python_ball(&yz_rows, &yz_rows[i], eps_i, p, false);
            let cz = count_python_ball(&z_rows, &z_rows[i], eps_i, p, false);
            let local = digamma(k as f64) - 1.0 / k as f64 + digamma(cz as f64)
                - digamma(cxz as f64)
                - digamma(cyz as f64);
            total += local / ln_base;
        }
    }
    total / n as f64
}

fn assert_metrics_close(a: f64, b: f64, ctx: &str) {
    if a == b || (a.is_nan() && b.is_nan()) {
        return;
    }
    assert!(
        (a - b).abs() <= 1e-9,
        "{ctx}: got {a}, expected {b} (difference {})",
        a - b
    );
}

#[test]
fn kl_global_local_and_cross_match_oracle_for_all_metrics() {
    let datasets = [
        (gaussian_data(28, 1, 7), gaussian_data(32, 1, 17)),
        (gaussian_data(28, 2, 8), gaussian_data(32, 2, 18)),
        (gaussian_data(28, 3, 9), gaussian_data(32, 3, 19)),
        (
            array![
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [2.0, 2.0],
                [2.0, 2.0]
            ],
            array![[0.1, 0.2], [1.1, 0.2], [0.1, 1.2], [1.1, 1.2], [2.2, 2.2]],
        ),
    ];

    for (p_idx, p) in METRICS.into_iter().enumerate() {
        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            for k in [1usize, 3] {
                for (data_idx, (data, reference)) in datasets.iter().enumerate() {
                    if k >= data.nrows() || k > reference.nrows() {
                        continue;
                    }
                    assert_eq!(data.ncols(), reference.ncols(), "dataset shapes must match");
                    let got: Vec<f64>;
                    let want: Vec<f64>;
                    let cross_got;
                    let cross_want;
                    match data.ncols() {
                        1 => {
                            let est = KozachenkoLeonenkoEntropy::<1>::new(data.clone(), k, 0.0)
                                .with_type(ksg_type)
                                .with_minkowski_p(p);
                            got = infomeasure::estimators::traits::LocalValues::local_values(&est)
                                .to_vec();
                            want = kl_oracle::<1>(data, k, ksg_type, p, std::f64::consts::E);
                            let est_ref =
                                KozachenkoLeonenkoEntropy::<1>::new(reference.clone(), k, 0.0)
                                    .with_type(ksg_type)
                                    .with_minkowski_p(p);
                            cross_got = est.cross_entropy(&est_ref);
                            cross_want = kl_cross_oracle::<1>(
                                data,
                                reference,
                                k,
                                ksg_type,
                                p,
                                std::f64::consts::E,
                            );
                            assert_metrics_close(
                                est.global_value(),
                                want.iter().sum::<f64>() / want.len() as f64,
                                &format!("kl global d1 p={p} k={k} type={ksg_type:?}"),
                            );
                        }
                        2 => {
                            let est = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), k, 0.0)
                                .with_type(ksg_type)
                                .with_minkowski_p(p);
                            got = infomeasure::estimators::traits::LocalValues::local_values(&est)
                                .to_vec();
                            want = kl_oracle::<2>(data, k, ksg_type, p, std::f64::consts::E);
                            let est_ref =
                                KozachenkoLeonenkoEntropy::<2>::new(reference.clone(), k, 0.0)
                                    .with_type(ksg_type)
                                    .with_minkowski_p(p);
                            cross_got = est.cross_entropy(&est_ref);
                            cross_want = kl_cross_oracle::<2>(
                                data,
                                reference,
                                k,
                                ksg_type,
                                p,
                                std::f64::consts::E,
                            );
                            assert_metrics_close(
                                est.global_value(),
                                want.iter().sum::<f64>() / want.len() as f64,
                                &format!("kl global d2 p={p} k={k} type={ksg_type:?}"),
                            );
                        }
                        3 => {
                            let est = KozachenkoLeonenkoEntropy::<3>::new(data.clone(), k, 0.0)
                                .with_type(ksg_type)
                                .with_minkowski_p(p);
                            got = infomeasure::estimators::traits::LocalValues::local_values(&est)
                                .to_vec();
                            want = kl_oracle::<3>(data, k, ksg_type, p, std::f64::consts::E);
                            let est_ref =
                                KozachenkoLeonenkoEntropy::<3>::new(reference.clone(), k, 0.0)
                                    .with_type(ksg_type)
                                    .with_minkowski_p(p);
                            cross_got = est.cross_entropy(&est_ref);
                            cross_want = kl_cross_oracle::<3>(
                                data,
                                reference,
                                k,
                                ksg_type,
                                p,
                                std::f64::consts::E,
                            );
                            assert_metrics_close(
                                est.global_value(),
                                want.iter().sum::<f64>() / want.len() as f64,
                                &format!("kl global d3 p={p} k={k} type={ksg_type:?}"),
                            );
                        }
                        _ => unreachable!(),
                    }
                    assert_eq!(got.len(), want.len());
                    for (idx, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                        assert_metrics_close(
                            *g,
                            *w,
                            &format!(
                                "kl local d={} p={p} k={k} type={ksg_type:?} idx={idx}",
                                data.ncols()
                            ),
                        );
                    }
                    assert_metrics_close(
                        cross_got,
                        cross_want,
                        &format!("kl cross d={} p={p} k={k} type={ksg_type:?}", data.ncols()),
                    );
                    assert!(p_idx < METRICS.len());
                    assert!(data_idx < datasets.len());
                }
            }
        }
    }
}

#[test]
fn renyi_and_tsallis_metric_matches_oracle_and_propagates_through_measures() {
    let x = gaussian_data(30, 2, 21);
    let y = gaussian_data(30, 1, 22);
    let z = gaussian_data(30, 1, 23);
    let q_ref = gaussian_data(35, 2, 24);

    for p in METRICS {
        for (alpha, renyi) in [
            (0.5, true),
            (1.0, true),
            (1.5, true),
            (0.5, false),
            (1.0, false),
            (1.5, false),
        ] {
            for k in [1usize, 3] {
                if renyi {
                    let h_x = RenyiEntropy::<2>::new(x.clone(), k, alpha, 0.0)
                        .with_minkowski_p(p)
                        .global_value();
                    assert_metrics_close(
                        h_x,
                        expfam_entropy_oracle(&x, k, alpha, p, true, std::f64::consts::E),
                        &format!("renyi h p={p} alpha={alpha} k={k}"),
                    );
                    let h_y = RenyiEntropy::<1>::new(y.clone(), k, alpha, 0.0)
                        .with_minkowski_p(p)
                        .global_value();
                    let h_xy = RenyiEntropy::<3>::new(
                        concatenate(Axis(1), &[x.view(), y.view()]).unwrap(),
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    let mi = RenyiMutualInformation2::<3, 2, 1>::new(
                        &[x.clone(), y.clone()],
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    assert_metrics_close(
                        mi,
                        h_x + h_y - h_xy,
                        &format!("renyi mi propagation p={p} alpha={alpha} k={k}"),
                    );

                    let h_xz = RenyiEntropy::<3>::new(
                        concatenate(Axis(1), &[x.view(), z.view()]).unwrap(),
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    let h_yz = RenyiEntropy::<2>::new(
                        concatenate(Axis(1), &[y.view(), z.view()]).unwrap(),
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    let h_xyz = RenyiEntropy::<4>::new(
                        concatenate(Axis(1), &[x.view(), y.view(), z.view()]).unwrap(),
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    let h_z = RenyiEntropy::<1>::new(z.clone(), k, alpha, 0.0)
                        .with_minkowski_p(p)
                        .global_value();
                    let cmi = RenyiConditionalMutualInformation::<2, 1, 1, 4, 3, 2>::new(
                        &[x.clone(), y.clone()],
                        &z,
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    assert_metrics_close(
                        cmi,
                        h_xz + h_yz - h_xyz - h_z,
                        &format!("renyi cmi propagation p={p} alpha={alpha} k={k}"),
                    );

                    let est = RenyiEntropy::<2>::new(x.clone(), k, alpha, 0.0).with_minkowski_p(p);
                    let est_q =
                        RenyiEntropy::<2>::new(q_ref.clone(), k, alpha, 0.0).with_minkowski_p(p);
                    assert_metrics_close(
                        est.cross_entropy(&est_q),
                        expfam_cross_oracle(&x, &q_ref, k, alpha, p, true, std::f64::consts::E),
                        &format!("renyi cross p={p} alpha={alpha} k={k}"),
                    );
                } else {
                    let h_x = TsallisEntropy::<2>::new(x.clone(), k, alpha, 0.0)
                        .with_minkowski_p(p)
                        .global_value();
                    assert_metrics_close(
                        h_x,
                        expfam_entropy_oracle(&x, k, alpha, p, false, std::f64::consts::E),
                        &format!("tsallis h p={p} q={alpha} k={k}"),
                    );
                    let h_y = TsallisEntropy::<1>::new(y.clone(), k, alpha, 0.0)
                        .with_minkowski_p(p)
                        .global_value();
                    let h_xy = TsallisEntropy::<3>::new(
                        concatenate(Axis(1), &[x.view(), y.view()]).unwrap(),
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    let mi = TsallisMutualInformation2::<3, 2, 1>::new(
                        &[x.clone(), y.clone()],
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    assert_metrics_close(
                        mi,
                        h_x + h_y - h_xy,
                        &format!("tsallis mi propagation p={p} q={alpha} k={k}"),
                    );

                    let h_xz = TsallisEntropy::<3>::new(
                        concatenate(Axis(1), &[x.view(), z.view()]).unwrap(),
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    let h_yz = TsallisEntropy::<2>::new(
                        concatenate(Axis(1), &[y.view(), z.view()]).unwrap(),
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    let h_xyz = TsallisEntropy::<4>::new(
                        concatenate(Axis(1), &[x.view(), y.view(), z.view()]).unwrap(),
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    let h_z = TsallisEntropy::<1>::new(z.clone(), k, alpha, 0.0)
                        .with_minkowski_p(p)
                        .global_value();
                    let cmi = TsallisConditionalMutualInformation::<2, 1, 1, 4, 3, 2>::new(
                        &[x.clone(), y.clone()],
                        &z,
                        k,
                        alpha,
                        0.0,
                    )
                    .with_minkowski_p(p)
                    .global_value();
                    assert_metrics_close(
                        cmi,
                        h_xz + h_yz - h_xyz - h_z,
                        &format!("tsallis cmi propagation p={p} q={alpha} k={k}"),
                    );

                    let est =
                        TsallisEntropy::<2>::new(x.clone(), k, alpha, 0.0).with_minkowski_p(p);
                    let est_q =
                        TsallisEntropy::<2>::new(q_ref.clone(), k, alpha, 0.0).with_minkowski_p(p);
                    assert_metrics_close(
                        est.cross_entropy(&est_q),
                        expfam_cross_oracle(&x, &q_ref, k, alpha, p, false, std::f64::consts::E),
                        &format!("tsallis cross p={p} q={alpha} k={k}"),
                    );
                }
            }
        }
    }
}

#[test]
fn ksg_metric_handles_duplicates_and_ties() {
    // Coarse grid with many duplicate coordinate values (Ties scenario from the
    // Python parity suite), plus a fully constant cloud where eps == 0.
    let n = 36usize;
    let ties = Array2::from_shape_fn((n, 1), |(i, _)| (i / 2) as f64);
    let grid = Array2::from_shape_fn((n, 2), |(i, j)| ((i + j) / 3) as f64);
    let constant = Array2::from_elem((12, 1), 2.5);

    for p in METRICS {
        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            for k in [1usize, 2, 4] {
                let mi =
                    KsgMutualInformation2::<3, 1, 2>::new(&[ties.clone(), grid.clone()], k, 0.0)
                        .with_type(ksg_type)
                        .with_minkowski_p(p)
                        .global_value();
                assert_metrics_close(
                    mi,
                    ksg_mi_oracle(&ties, &grid, k, ksg_type, p, std::f64::consts::E),
                    &format!("ksg ties mi p={p} k={k} type={ksg_type:?}"),
                );

                let cmi = KsgConditionalMutualInformation::<1, 2, 1, 4, 2, 3>::new(
                    &[ties.clone(), grid.clone()],
                    &ties,
                    k,
                    0.0,
                )
                .with_type(ksg_type)
                .with_minkowski_p(p)
                .global_value();
                assert_metrics_close(
                    cmi,
                    ksg_cmi_oracle(&ties, &grid, &ties, k, ksg_type, p, std::f64::consts::E),
                    &format!("ksg ties cmi p={p} k={k} type={ksg_type:?}"),
                );

                if k <= 4 {
                    let const_mi = KsgMutualInformation2::<2, 1, 1>::new(
                        &[constant.clone(), constant.clone()],
                        k.min(4),
                        0.0,
                    )
                    .with_type(ksg_type)
                    .with_minkowski_p(p)
                    .global_value();
                    assert_metrics_close(
                        const_mi,
                        ksg_mi_oracle(
                            &constant,
                            &constant,
                            k.min(4),
                            ksg_type,
                            p,
                            std::f64::consts::E,
                        ),
                        &format!("ksg constant mi p={p} k={k} type={ksg_type:?}"),
                    );
                }
            }
        }
    }
}

#[test]
fn renyi_tsallis_kl_transfer_entropy_and_cte_propagate_metric() {
    let n = 60usize;
    let src = gaussian_data(n, 1, 31);
    let dst = gaussian_data(n, 1, 32);
    let cond = gaussian_data(n, 1, 33);

    let (yf, yp, xp) = te_observations_const::<f64, 1, 1, 1, 1, 1, 3, 2, 1, 2>(&src, &dst, false);
    let (yf_cte, yp_cte, xp_cte, zp_cte) =
        cte_observations_const::<f64, 1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>(&src, &dst, &cond, false);
    let xpyp = concatenate(Axis(1), &[xp.view(), yp.view()]).unwrap();
    let yfyp = concatenate(Axis(1), &[yf.view(), yp.view()]).unwrap();
    let xpyfyp = concatenate(Axis(1), &[xp.view(), yf.view(), yp.view()]).unwrap();
    let xpypzp = concatenate(Axis(1), &[xp_cte.view(), yp_cte.view(), zp_cte.view()]).unwrap();
    let yfypzp = concatenate(Axis(1), &[yf_cte.view(), yp_cte.view(), zp_cte.view()]).unwrap();
    let xpyfypzp = concatenate(
        Axis(1),
        &[xp_cte.view(), yf_cte.view(), yp_cte.view(), zp_cte.view()],
    )
    .unwrap();
    let ypzp = concatenate(Axis(1), &[yp_cte.view(), zp_cte.view()]).unwrap();

    for p in METRICS {
        // Rényi (alpha = 0.75) TE/CTE propagation through entropy combinations.
        let alpha = 0.75;
        let te_renyi =
            RenyiTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&src, &dst, 2, alpha, 0.0)
                .with_minkowski_p(p)
                .global_value();
        let h_xpyp = RenyiEntropy::<2>::new(xpyp.clone(), 2, alpha, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_yfyp = RenyiEntropy::<2>::new(yfyp.clone(), 2, alpha, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_xpyfyp = RenyiEntropy::<3>::new(xpyfyp.clone(), 2, alpha, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_yp = RenyiEntropy::<1>::new(yp.clone(), 2, alpha, 0.0)
            .with_minkowski_p(p)
            .global_value();
        assert_metrics_close(
            te_renyi,
            h_xpyp + h_yfyp - h_xpyfyp - h_yp,
            &format!("renyi te p={p}"),
        );

        let cte_renyi = RenyiConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
            &src, &dst, &cond, 2, alpha, 0.0,
        )
        .with_minkowski_p(p)
        .global_value();
        let h_xpypzp = RenyiEntropy::<3>::new(xpypzp.clone(), 2, alpha, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_yfypzp = RenyiEntropy::<3>::new(yfypzp.clone(), 2, alpha, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_xpyfypzp = RenyiEntropy::<4>::new(xpyfypzp.clone(), 2, alpha, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_ypzp = RenyiEntropy::<2>::new(ypzp.clone(), 2, alpha, 0.0)
            .with_minkowski_p(p)
            .global_value();
        assert_metrics_close(
            cte_renyi,
            h_xpypzp + h_yfypzp - h_xpyfypzp - h_ypzp,
            &format!("renyi cte p={p}"),
        );

        // Tsallis (q = 1.25) TE/CTE propagation.
        let q = 1.25;
        let te_tsallis =
            TsallisTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&src, &dst, 2, q, 0.0)
                .with_minkowski_p(p)
                .global_value();
        let h_xpyp = TsallisEntropy::<2>::new(xpyp.clone(), 2, q, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_yfyp = TsallisEntropy::<2>::new(yfyp.clone(), 2, q, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_xpyfyp = TsallisEntropy::<3>::new(xpyfyp.clone(), 2, q, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_yp = TsallisEntropy::<1>::new(yp.clone(), 2, q, 0.0)
            .with_minkowski_p(p)
            .global_value();
        assert_metrics_close(
            te_tsallis,
            h_xpyp + h_yfyp - h_xpyfyp - h_yp,
            &format!("tsallis te p={p}"),
        );

        let cte_tsallis =
            TsallisConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
                &src, &dst, &cond, 2, q, 0.0,
            )
            .with_minkowski_p(p)
            .global_value();
        let h_xpypzp = TsallisEntropy::<3>::new(xpypzp.clone(), 2, q, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_yfypzp = TsallisEntropy::<3>::new(yfypzp.clone(), 2, q, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_xpyfypzp = TsallisEntropy::<4>::new(xpyfypzp.clone(), 2, q, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_ypzp = TsallisEntropy::<2>::new(ypzp.clone(), 2, q, 0.0)
            .with_minkowski_p(p)
            .global_value();
        assert_metrics_close(
            cte_tsallis,
            h_xpypzp + h_yfypzp - h_xpyfypzp - h_ypzp,
            &format!("tsallis cte p={p}"),
        );

        // KL TE/CTE propagation.
        let te_kl =
            KozachenkoLeonenkoTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&src, &dst, 2, 0.0)
                .with_minkowski_p(p)
                .global_value();
        let h_xpyp = KozachenkoLeonenkoEntropy::<2>::new(xpyp.clone(), 2, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_yfyp = KozachenkoLeonenkoEntropy::<2>::new(yfyp.clone(), 2, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_xpyfyp = KozachenkoLeonenkoEntropy::<3>::new(xpyfyp.clone(), 2, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_yp = KozachenkoLeonenkoEntropy::<1>::new(yp.clone(), 2, 0.0)
            .with_minkowski_p(p)
            .global_value();
        assert_metrics_close(
            te_kl,
            h_xpyp + h_yfyp - h_xpyfyp - h_yp,
            &format!("kl te p={p}"),
        );

        let cte_kl =
            KozachenkoLeonenkoConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
                &src, &dst, &cond, 2, 0.0,
            )
            .with_minkowski_p(p)
            .global_value();
        let h_xpypzp = KozachenkoLeonenkoEntropy::<3>::new(xpypzp.clone(), 2, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_yfypzp = KozachenkoLeonenkoEntropy::<3>::new(yfypzp.clone(), 2, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_xpyfypzp = KozachenkoLeonenkoEntropy::<4>::new(xpyfypzp.clone(), 2, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let h_ypzp = KozachenkoLeonenkoEntropy::<2>::new(ypzp.clone(), 2, 0.0)
            .with_minkowski_p(p)
            .global_value();
        assert_metrics_close(
            cte_kl,
            h_xpypzp + h_yfypzp - h_xpyfypzp - h_ypzp,
            &format!("kl cte p={p}"),
        );
    }
}

#[test]
fn ksg_metric_matches_oracle_for_mi_cmi_te_cte() {
    let x = gaussian_data(36, 1, 41);
    let y = gaussian_data(36, 1, 42);
    let z = gaussian_data(36, 1, 43);
    let x2 = gaussian_data(36, 2, 44);

    for p in METRICS {
        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            for k in [1usize, 3] {
                let mi = KsgMutualInformation2::<2, 1, 1>::new(&[x.clone(), y.clone()], k, 0.0)
                    .with_type(ksg_type)
                    .with_minkowski_p(p)
                    .global_value();
                assert_metrics_close(
                    mi,
                    ksg_mi_oracle(&x, &y, k, ksg_type, p, std::f64::consts::E),
                    &format!("ksg mi p={p} k={k} type={ksg_type:?}"),
                );

                let mi2 = KsgMutualInformation2::<3, 2, 1>::new(&[x2.clone(), y.clone()], k, 0.0)
                    .with_type(ksg_type)
                    .with_minkowski_p(p)
                    .global_value();
                assert_metrics_close(
                    mi2,
                    ksg_mi_oracle(&x2, &y, k, ksg_type, p, std::f64::consts::E),
                    &format!("ksg mi d3 p={p} k={k} type={ksg_type:?}"),
                );

                let cmi = KsgConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
                    &[x.clone(), y.clone()],
                    &z,
                    k,
                    0.0,
                )
                .with_type(ksg_type)
                .with_minkowski_p(p)
                .global_value();
                assert_metrics_close(
                    cmi,
                    ksg_cmi_oracle(&x, &y, &z, k, ksg_type, p, std::f64::consts::E),
                    &format!("ksg cmi p={p} k={k} type={ksg_type:?}"),
                );
            }
        }
    }

    // TE / CTE propagate the metric into their internal CMI and agree with the
    // independent CMI oracle.
    let n = 70usize;
    let src = gaussian_data(n, 1, 51);
    let dst = gaussian_data(n, 1, 52);
    let cond = gaussian_data(n, 1, 53);
    let (yf, yp, xp) = te_observations_const::<f64, 1, 1, 1, 1, 1, 3, 2, 1, 2>(&src, &dst, false);
    let (yf_cte, yp_cte, xp_cte, zp_cte) =
        cte_observations_const::<f64, 1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>(&src, &dst, &cond, false);
    let ypzp = concatenate(Axis(1), &[yp_cte.view(), zp_cte.view()]).unwrap();

    for p in METRICS {
        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            let k = 3usize;
            let te = KsgTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&src, &dst, k, 0.0)
                .with_type(ksg_type)
                .with_minkowski_p(p)
                .global_value();
            assert_metrics_close(
                te,
                ksg_cmi_oracle(&xp, &yf, &yp, k, ksg_type, p, std::f64::consts::E),
                &format!("ksg te p={p} type={ksg_type:?}"),
            );

            let cte = KsgConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
                &src, &dst, &cond, k, 0.0,
            )
            .with_type(ksg_type)
            .with_minkowski_p(p)
            .global_value();
            assert_metrics_close(
                cte,
                ksg_cmi_oracle(&xp_cte, &yf_cte, &ypzp, k, ksg_type, p, std::f64::consts::E),
                &format!("ksg cte p={p} type={ksg_type:?}"),
            );
        }
    }
}

fn p_kwarg(p: f64) -> String {
    if p.is_infinite() {
        "np.inf".to_string()
    } else {
        format!("{p}")
    }
}

fn flattened(data: &Array2<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(data.len());
    for row in data.rows() {
        out.extend(row.iter().copied());
    }
    out
}

#[test]
fn kl_and_ksg_python_parity_for_all_minkowski_metrics() {
    let data = gaussian_data(48, 2, 71);
    let flat = flattened(&data);
    let reference = gaussian_data(48, 2, 72);
    let flat_ref = flattened(&reference);

    let x = gaussian_data(60, 1, 81);
    let y = gaussian_data(60, 1, 82);
    let z = gaussian_data(60, 1, 83);
    let x_py = rows(&x);
    let y_py = rows(&y);
    let z_py = rows(&z);

    for p in METRICS {
        let p_text = p_kwarg(p);

        // KL entropy global + cross entropy (equal-size clouds so both
        // normalization conventions coincide).
        let kl = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 3, 0.0).with_minkowski_p(p);
        let kl_py = python::calculate_entropy_float_nd(
            &flat,
            2,
            "kl",
            &[
                ("k".to_string(), "3".to_string()),
                ("minkowski_p".to_string(), p_text.clone()),
                ("noise_level".to_string(), "0".to_string()),
            ],
        )
        .unwrap();
        assert_abs_diff_eq!(kl.global_value(), kl_py, epsilon = 1e-8);

        let kl_ref =
            KozachenkoLeonenkoEntropy::<2>::new(reference.clone(), 3, 0.0).with_minkowski_p(p);
        let kl_cross_py = python::calculate_cross_entropy_float_nd(
            &flat,
            &flat_ref,
            2,
            "kl",
            &[
                ("k".to_string(), "3".to_string()),
                ("minkowski_p".to_string(), p_text.clone()),
                ("noise_level".to_string(), "0".to_string()),
            ],
        )
        .unwrap();
        assert_abs_diff_eq!(kl.cross_entropy(&kl_ref), kl_cross_py, epsilon = 1e-8);

        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            let ksg_type_id = if ksg_type == KsgType::Type1 { "1" } else { "2" };
            let k = 3usize;

            let mi = KsgMutualInformation2::<2, 1, 1>::new(&[x.clone(), y.clone()], k, 0.0)
                .with_type(ksg_type)
                .with_minkowski_p(p)
                .global_value();
            let mi_py = python::calculate_mi(
                &[x_py.clone(), y_py.clone()],
                "ksg",
                &[
                    ("k".to_string(), k.to_string()),
                    ("ksg_id".to_string(), ksg_type_id.to_string()),
                    ("noise_level".to_string(), "0".to_string()),
                    ("minkowski_p".to_string(), p_text.clone()),
                ],
            )
            .unwrap();
            assert_abs_diff_eq!(mi, mi_py, epsilon = 1e-8);

            let cmi = KsgConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
                &[x.clone(), y.clone()],
                &z,
                k,
                0.0,
            )
            .with_type(ksg_type)
            .with_minkowski_p(p)
            .global_value();
            let cmi_py = python::calculate_cmi(
                &[x_py.clone(), y_py.clone()],
                &z_py,
                "ksg",
                &[
                    ("k".to_string(), k.to_string()),
                    ("ksg_id".to_string(), ksg_type_id.to_string()),
                    ("noise_level".to_string(), "0".to_string()),
                    ("minkowski_p".to_string(), p_text.clone()),
                ],
            )
            .unwrap();
            assert_abs_diff_eq!(cmi, cmi_py, epsilon = 1e-8);

            let te = KsgTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&x, &y, k, 0.0)
                .with_type(ksg_type)
                .with_minkowski_p(p)
                .global_value();
            let te_py = python::calculate_te(
                &flattened(&x),
                &flattened(&y),
                "ksg",
                &[
                    ("k".to_string(), k.to_string()),
                    ("ksg_id".to_string(), ksg_type_id.to_string()),
                    ("noise_level".to_string(), "0".to_string()),
                    ("minkowski_p".to_string(), p_text.clone()),
                    ("src_hist_len".to_string(), "1".to_string()),
                    ("dest_hist_len".to_string(), "1".to_string()),
                ],
            )
            .unwrap();
            assert_abs_diff_eq!(te, te_py, epsilon = 1e-8);

            let cte = KsgConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
                &x, &y, &z, k, 0.0,
            )
            .with_type(ksg_type)
            .with_minkowski_p(p)
            .global_value();
            let cte_py = python::calculate_cte(
                &flattened(&x),
                &flattened(&y),
                &flattened(&z),
                "ksg",
                &[
                    ("k".to_string(), k.to_string()),
                    ("ksg_id".to_string(), ksg_type_id.to_string()),
                    ("noise_level".to_string(), "0".to_string()),
                    ("minkowski_p".to_string(), p_text.clone()),
                    ("src_hist_len".to_string(), "1".to_string()),
                    ("dest_hist_len".to_string(), "1".to_string()),
                    ("cond_hist_len".to_string(), "1".to_string()),
                ],
            )
            .unwrap();
            assert_abs_diff_eq!(cte, cte_py, epsilon = 1e-8);
        }
    }
}

#[test]
fn ksg_ties_python_parity_for_all_minkowski_metrics() {
    let n = 36usize;
    let ties = Array2::from_shape_fn((n, 1), |(i, _)| (i / 2) as f64);
    let grid = Array2::from_shape_fn((n, 2), |(i, j)| ((i + j) / 3) as f64);
    let ties_py = rows(&ties);
    let grid_py = rows(&grid);
    let k = 2usize;

    for p in METRICS {
        let p_text = p_kwarg(p);
        for ksg_type in [KsgType::Type1, KsgType::Type2] {
            let ksg_type_id = if ksg_type == KsgType::Type1 { "1" } else { "2" };
            let kwargs_mi = [
                ("k".to_string(), k.to_string()),
                ("ksg_id".to_string(), ksg_type_id.to_string()),
                ("noise_level".to_string(), "0".to_string()),
                ("minkowski_p".to_string(), p_text.clone()),
            ];
            let mi = KsgMutualInformation2::<3, 1, 2>::new(&[ties.clone(), grid.clone()], k, 0.0)
                .with_type(ksg_type)
                .with_minkowski_p(p)
                .global_value();
            let mi_py =
                python::calculate_mi(&[ties_py.clone(), grid_py.clone()], "ksg", &kwargs_mi)
                    .unwrap();
            assert_abs_diff_eq!(mi, mi_py, epsilon = 1e-8);

            let cmi = KsgConditionalMutualInformation::<1, 2, 1, 4, 2, 3>::new(
                &[ties.clone(), grid.clone()],
                &ties,
                k,
                0.0,
            )
            .with_type(ksg_type)
            .with_minkowski_p(p)
            .global_value();
            let cmi_py = python::calculate_cmi(
                &[ties_py.clone(), grid_py.clone()],
                &ties_py,
                "ksg",
                &kwargs_mi,
            )
            .unwrap();
            assert_abs_diff_eq!(cmi, cmi_py, epsilon = 1e-8);
        }
    }
}

#[test]
fn metric_shims_defaults_and_validation_are_compatible() {
    let data = gaussian_data(24, 2, 61);
    let other = gaussian_data(24, 2, 62);
    let arr1 = gaussian_data(24, 1, 63);

    for p in METRICS {
        let metric = MinkowskiP::new(p);
        assert_eq!(
            MinkowskiP::from_chebyshev(metric.is_chebyshev()),
            if metric.is_chebyshev() {
                MinkowskiP::INF
            } else {
                MinkowskiP::TWO
            }
        );
        let shim_true = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0)
            .with_chebyshev(true)
            .global_value();
        let explicit_inf = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0)
            .with_minkowski_p(f64::INFINITY)
            .global_value();
        assert_eq!(shim_true.to_bits(), explicit_inf.to_bits());
        let shim_false = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0)
            .with_chebyshev(false)
            .global_value();
        let explicit_two = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0)
            .with_minkowski_p(2.0)
            .global_value();
        assert_eq!(shim_false.to_bits(), explicit_two.to_bits());

        // New p path agrees between f64 builder and validated enum builder.
        let a = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let b = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0)
            .with_metric(metric)
            .global_value();
        assert_eq!(a.to_bits(), b.to_bits());

        // Renyi/Tsallis shims and builders.
        let r_a = RenyiEntropy::<2>::new(data.clone(), 2, 0.5, 0.0)
            .with_chebyshev(metric.is_chebyshev())
            .global_value();
        let r_b = RenyiEntropy::<2>::new(data.clone(), 2, 0.5, 0.0)
            .with_metric(if metric.is_chebyshev() {
                MinkowskiP::INF
            } else {
                MinkowskiP::TWO
            })
            .global_value();
        assert_eq!(r_a.to_bits(), r_b.to_bits());
        let t_a = TsallisEntropy::<2>::new(data.clone(), 2, 0.5, 0.0)
            .with_chebyshev(metric.is_chebyshev())
            .global_value();
        let t_b = TsallisEntropy::<2>::new(data.clone(), 2, 0.5, 0.0)
            .with_metric(if metric.is_chebyshev() {
                MinkowskiP::INF
            } else {
                MinkowskiP::TWO
            })
            .global_value();
        assert_eq!(t_a.to_bits(), t_b.to_bits());

        let _ = RenyiEntropy::<2>::new(data.clone(), 2, 0.5, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let _ = TsallisEntropy::<2>::new(data.clone(), 2, 0.5, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let _ = KozachenkoLeonenkoMutualInformation2::<2, 1, 1>::new(
            &[arr1.clone(), arr1.clone()],
            2,
            0.0,
        )
        .with_minkowski_p(p)
        .global_value();
        let _ = RenyiMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.5, 0.0)
            .with_minkowski_p(p)
            .global_value();
        let _ =
            TsallisMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.5, 0.0)
                .with_minkowski_p(p)
                .global_value();
    }

    // Defaults: KL and KSG use Chebyshev, Rényi and Tsallis use Euclidean.
    let kl = KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0);
    assert_eq!(kl.metric, MinkowskiP::INF);
    assert!(kl.use_chebyshev());
    assert_eq!(
        kl.global_value().to_bits(),
        KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0)
            .with_minkowski_p(f64::INFINITY)
            .global_value()
            .to_bits()
    );
    let renyi = RenyiEntropy::<2>::new(data.clone(), 2, 0.5, 0.0);
    assert_eq!(renyi.metric, MinkowskiP::TWO);
    let tsallis = TsallisEntropy::<2>::new(data.clone(), 2, 0.5, 0.0);
    assert_eq!(tsallis.metric, MinkowskiP::TWO);
    let ksg = KsgMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.0);
    assert_eq!(ksg.metric, MinkowskiP::INF);
    assert!(ksg.use_chebyshev());

    // Defaults match old `.with_chebyshev` shims for KL/KSG and `.with_chebyshev(false)` for Renyi/Tsallis.
    assert_eq!(
        kl.cross_entropy(&KozachenkoLeonenkoEntropy::<2>::new(other.clone(), 2, 0.0))
            .to_bits(),
        KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0)
            .with_minkowski_p(f64::INFINITY)
            .cross_entropy(
                &KozachenkoLeonenkoEntropy::<2>::new(other.clone(), 2, 0.0)
                    .with_minkowski_p(f64::INFINITY)
            )
            .to_bits()
    );
    let ksg_cheb = KsgMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.0)
        .with_chebyshev(true)
        .global_value();
    let ksg_inf = KsgMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.0)
        .with_minkowski_p(f64::INFINITY)
        .global_value();
    assert_eq!(ksg_cheb.to_bits(), ksg_inf.to_bits());
    let ksg_two_shim = KsgMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.0)
        .with_chebyshev(false)
        .global_value();
    let ksg_two_p = KsgMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.0)
        .with_minkowski_p(2.0)
        .global_value();
    assert_eq!(ksg_two_shim.to_bits(), ksg_two_p.to_bits());
    let _ = KozachenkoLeonenkoConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
        &[arr1.clone(), arr1.clone()],
        &arr1,
        2,
        0.0,
    )
    .with_minkowski_p(1.5)
    .global_value();
    let _ = KsgConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
        &[arr1.clone(), arr1.clone()],
        &arr1,
        2,
        0.0,
    )
    .with_minkowski_p(1.5)
    .global_value();
    let _ = KsgTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&arr1, &arr1, 2, 0.0)
        .with_minkowski_p(1.5)
        .global_value();

    // Invalid p must be rejected by the builder API.
    for bad in [f64::NAN, 0.0, 0.5, f64::NEG_INFINITY] {
        assert!(
            std::panic::catch_unwind(|| {
                KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0).with_minkowski_p(bad)
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                RenyiEntropy::<2>::new(data.clone(), 2, 0.5, 0.0).with_minkowski_p(bad)
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                TsallisEntropy::<2>::new(data.clone(), 2, 0.5, 0.0).with_minkowski_p(bad)
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                KsgMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.0)
                    .with_minkowski_p(bad)
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                KsgConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
                    &[arr1.clone(), arr1.clone()],
                    &arr1,
                    2,
                    0.0,
                )
                .with_minkowski_p(bad)
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                KsgTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&arr1, &arr1, 2, 0.0)
                    .with_minkowski_p(bad)
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                KsgConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
                    &arr1, &arr1, &arr1, 2, 0.0,
                )
                .with_minkowski_p(bad)
            })
            .is_err()
        );
    }
    let _ = KsgConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
        &arr1, &arr1, &arr1, 2, 0.0,
    )
    .with_minkowski_p(3.0)
    .global_value();
}

#[test]
fn all_estimator_builders_map_and_canonicalize_metric() {
    let data = gaussian_data(24, 2, 61);
    let arr1 = gaussian_data(24, 1, 63);

    macro_rules! check_builders {
        ($label:expr, $make:expr) => {{
            let make = $make;
            let base = make();
            assert!(base.metric.p() >= 1.0, "{} default metric invalid", $label);

            let cheb = make().with_chebyshev(true);
            assert_eq!(cheb.metric, MinkowskiP::INF, "{} cheb true", $label);
            assert!(cheb.use_chebyshev(), "{} cheb getter true", $label);

            let euclid = make().with_chebyshev(false);
            assert_eq!(euclid.metric, MinkowskiP::TWO, "{} cheb false", $label);
            assert!(!euclid.use_chebyshev(), "{} cheb getter false", $label);

            let general = make().with_minkowski_p(1.5);
            assert_eq!(general.metric.p(), 1.5, "{} general p", $label);
            assert_eq!(general.metric, MinkowskiP::new(1.5));
            assert!(!general.use_chebyshev(), "{} general getter", $label);

            let one = make().with_minkowski_p(1.0);
            assert_eq!(one.metric, MinkowskiP::ONE, "{} p=1", $label);
            let three = make().with_metric(MinkowskiP::new(3.0));
            assert_eq!(
                three.metric,
                MinkowskiP::THREE,
                "{} with_metric p=3",
                $label
            );

            let inf = make().with_minkowski_p(f64::INFINITY);
            assert_eq!(inf.metric, MinkowskiP::INF, "{} p=inf canonical", $label);
            assert!(inf.use_chebyshev());
            let inf_via_metric = make().with_metric(MinkowskiP::new(f64::INFINITY));
            assert_eq!(inf_via_metric.metric, MinkowskiP::INF);
            assert_eq!(inf_via_metric.metric, inf.metric);

            for bad in [f64::NAN, -1.0, 0.0, 0.5, f64::NEG_INFINITY] {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let est = make();
                    let _ = est.with_minkowski_p(bad);
                }));
                assert!(result.is_err(), "{} must reject invalid p={bad}", $label);
            }
        }};
    }

    check_builders!("kl_entropy", || {
        KozachenkoLeonenkoEntropy::<2>::new(data.clone(), 2, 0.0)
    });
    check_builders!("kl_mi2", || {
        KozachenkoLeonenkoMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.0)
    });
    check_builders!("kl_cmi", || {
        KozachenkoLeonenkoConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
            &[arr1.clone(), arr1.clone()],
            &arr1,
            2,
            0.0,
        )
    });
    check_builders!("kl_te", || {
        KozachenkoLeonenkoTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&arr1, &arr1, 2, 0.0)
    });
    check_builders!("kl_cte", || {
        KozachenkoLeonenkoConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
            &arr1, &arr1, &arr1, 2, 0.0,
        )
    });

    check_builders!("renyi_entropy", || {
        RenyiEntropy::<2>::new(data.clone(), 2, 0.5, 0.0)
    });
    check_builders!("renyi_mi2", || {
        RenyiMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.5, 0.0)
    });
    check_builders!("renyi_cmi", || {
        RenyiConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
            &[arr1.clone(), arr1.clone()],
            &arr1,
            2,
            0.5,
            0.0,
        )
    });
    check_builders!("renyi_te", || {
        RenyiTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&arr1, &arr1, 2, 0.5, 0.0)
    });
    check_builders!("renyi_cte", || {
        RenyiConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
            &arr1, &arr1, &arr1, 2, 0.5, 0.0,
        )
    });

    check_builders!("tsallis_entropy", || {
        TsallisEntropy::<2>::new(data.clone(), 2, 0.5, 0.0)
    });
    check_builders!("tsallis_mi2", || {
        TsallisMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.5, 0.0)
    });
    check_builders!("tsallis_cmi", || {
        TsallisConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
            &[arr1.clone(), arr1.clone()],
            &arr1,
            2,
            0.5,
            0.0,
        )
    });
    check_builders!("tsallis_te", || {
        TsallisTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&arr1, &arr1, 2, 0.5, 0.0)
    });
    check_builders!("tsallis_cte", || {
        TsallisConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
            &arr1, &arr1, &arr1, 2, 0.5, 0.0,
        )
    });

    check_builders!("ksg_mi2", || {
        KsgMutualInformation2::<2, 1, 1>::new(&[arr1.clone(), arr1.clone()], 2, 0.0)
    });
    check_builders!("ksg_cmi", || {
        KsgConditionalMutualInformation::<1, 1, 1, 3, 2, 2>::new(
            &[arr1.clone(), arr1.clone()],
            &arr1,
            2,
            0.0,
        )
    });
    check_builders!("ksg_te", || {
        KsgTransferEntropy::<1, 1, 1, 1, 1, 3, 2, 1, 2>::new(&arr1, &arr1, 2, 0.0)
    });
    check_builders!("ksg_cte", || {
        KsgConditionalTransferEntropy::<1, 1, 1, 1, 1, 1, 1, 4, 3, 2, 3>::new(
            &arr1, &arr1, &arr1, 2, 0.0,
        )
    });
}

#[test]
fn runtime_tree_and_dataset_reject_invalid_p_and_canonicalize_inf() {
    let points = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]];
    let data = array![[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]];
    let dataset =
        infomeasure::estimators::approaches::common_nd::dataset::NdDataset::<2>::from_array2(data);

    let inf_tree = infomeasure::estimators::approaches::common_nd::RuntimeKdTree::new(
        &points,
        MinkowskiP::new(f64::INFINITY),
    );
    assert_eq!(inf_tree.metric(), MinkowskiP::INF);

    for bad in [f64::NAN, -1.0, 0.0, 0.5, f64::NEG_INFINITY] {
        assert!(
            std::panic::catch_unwind(|| {
                let _ = dataset.kth_neighbor_radii_minkowski(bad, 1);
            })
            .is_err(),
            "NdDataset must reject invalid p={bad}"
        );
        assert!(
            std::panic::catch_unwind(|| {
                let _ = infomeasure::estimators::approaches::common_nd::RuntimeKdTree::<
                    2,
                >::with_minkowski_p(&points, bad);
            })
            .is_err(),
            "RuntimeKdTree must reject invalid p={bad}"
        );
    }
    let inf_radii = dataset.kth_neighbor_radii_with_metric(MinkowskiP::new(f64::INFINITY), 1);
    assert_eq!(inf_radii, dataset.kth_neighbor_radii_chebyshev(1));
}
