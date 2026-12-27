// SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>
//
// SPDX-License-Identifier: MIT OR Apache-2.0

// Common N-D dataset utilities shared by continuous estimators (kernel, kNN-based, MI/TE)

pub mod dataset;
pub mod metric;
pub mod runtime_tree;
pub(crate) use dataset::{KdTreeExpfam, KdTreeKernel};
pub use metric::MinkowskiP;
pub use runtime_tree::{RuntimeKdTree, RuntimeQueryScratch};
