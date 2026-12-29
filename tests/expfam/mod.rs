// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Module containing tests for exponential family entropy estimators.
mod expfam_gpu_parity;
mod kl_core_parity;
mod kl_joint_cross_parity;
mod kl_python_parity;
mod ksg_parallel_parity;
mod ksg_parity;
mod ksg_sanity;
mod ksg_test;
mod minkowski_metric;
mod python_validation_expfam;
mod renyi_parity;
mod renyi_python_parity;
mod renyi_tsallis_core_parity;
#[cfg(feature = "expfam-runtime")]
mod runtime_api;
#[cfg(feature = "expfam-runtime")]
mod runtime_mi_cmi;
#[cfg(feature = "expfam-runtime")]
mod runtime_support;
#[cfg(feature = "expfam-runtime")]
mod runtime_te_cte;
mod tsallis_parity;
mod tsallis_python_parity;
