// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Module containing tests for kernel entropy estimators.
mod box_kernel_gpu_test;
mod kernel_core_parity;
mod kernel_entropy_test;
mod kernel_gpu_parity;
mod kernel_joint_cross_parity;
mod kernel_mi_te_parity;
mod kernel_optimization_test;
#[cfg(feature = "kernel-runtime")]
mod kernel_runtime_api;
