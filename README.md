<!--
SPDX-FileCopyrightText: 2025-2026 Carlson Büth <code@cbueth.de>

SPDX-License-Identifier: MIT OR Apache-2.0
-->

[![status-badge](https://ci.codeberg.org/api/badges/16039/status.svg)](https://ci.codeberg.org/repos/16039)
[![docs.rs](https://docs.rs/infomeasure/badge.svg)](https://docs.rs/infomeasure)
[![crates.io](https://img.shields.io/crates/v/infomeasure.svg)](https://crates.io/crates/infomeasure)
[![rustc](https://img.shields.io/badge/rust-1.70%2B-orange.svg)](https://www.rust-lang.org)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSES/MIT.txt)
[![Website](https://img.shields.io/badge/website-infomeasure.org-0f8f8a)](https://infomeasure.org/)
[![Benchmarks](https://img.shields.io/badge/benchmarks-visit-8A2BE2)](https://infomeasure.org/benchmarks/)

> **v0.8.0 — Now available!**
> All core features of the [infomeasure Python package](https://github.com/cbueth/infomeasure)
> have been reimplemented in Rust.
> Try it out with our [Rust Guide](https://docs.rs/infomeasure/latest/infomeasure/guide/index.html)
> and [report issues or suggestions](https://codeberg.org/cbueth/infomeasure-rs/issues).
> Find the [benchmark and interactive Rust vs Python performance comparison here](https://infomeasure.org/benchmarks/).
> Project home: <https://infomeasure.org/>.
> Paper: [Entropy 28(12):1309](https://doi.org/10.3390/e28121309).

# infomeasure-rs

High-performance Rust library for information-theoretic measures with multiple estimation approaches.

## What This Does

`infomeasure-rs` computes **entropy**, **mutual information**, **transfer entropy**, and the **Kullback–Leibler** and **Jensen–Shannon** divergences from data using four different estimation strategies:

- **Discrete**: For categorical data with 11+ bias-corrected estimators
- **Kernel**: For continuous data with optional GPU or CPU-parallel acceleration
- **Ordinal**: For time series using permutation patterns
- **Exponential Family**: For high-dimensional data using k-NN

It also works as a **model-agnostic evaluation layer** for representation
learning: feed in embeddings from an external encoder and use the global and
pointwise (local) MI/CMI/TE estimators to measure how much information they
retain, alongside the classical estimators as baselines against neural MI
estimators such as MINE, InfoNCE/NWJ, and Donsker–Varadhan.

## Installation

```toml
[dependencies]
infomeasure = "0.8.0"
```

## Quick Start

```rust
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::GlobalValue;
use ndarray::array;

// Discrete entropy
let data = array![1, 2, 1, 3, 2, 1];
let entropy = Entropy::new_discrete(data).global_value();
println!("Entropy: {}", entropy);

// Kernel entropy for continuous data
let continuous = array![[1.0, 1.5], [2.0, 3.0], [4.0, 5.0]];
let kernel_entropy = Entropy::nd_kernel::<2>(continuous, 1.0).global_value();
println!("Kernel entropy: {}", kernel_entropy);

// Divergences between two distributions
use infomeasure::estimators::composite_measures::{Kld, jsd};

let p = Entropy::new_discrete(array![0, 0, 0, 1, 1, 2]);
let q = Entropy::new_discrete(array![0, 0, 1, 1, 2, 2]);
let kld = p.kld(&q);          // KLD(P||Q) = H_Q(P) - H(P), asymmetric
let jsd = jsd(&[p, q], None).expect("valid JSD inputs"); // symmetric, bounded by ln(2)
println!("KLD: {kld}, JSD: {jsd}");
```

## Optional Features

Two **opt-in accelerators** are available. Both are off by default and change
*when*, not *what*, is computed — values are identical to the plain CPU path.

- **`gpu`**: GPU acceleration (wgpu → Vulkan / Metal / DX12 / WebGPU) for kernel
  density estimation, the discrete histogram, and the dense k-NN tier of the
  exponential-family (kNN) estimators. Preferred for large, dense workloads on
  machines with a hardware adapter; the expfam tier additionally needs
  high-dimensional data (see the guide).
- **`parallel`**: CPU multi-threading (rayon) for the query-parallel kernel
  loops and the expfam/KSG kNN queries. Use it on GPU-less machines, or below
  the GPU size gate; the Gaussian kernel gains roughly **6–8×** at a few
  thousand points on a multi-core CPU.

Enable either, or both (when both are on, the GPU gate decides first and
`parallel` only covers the CPU fallback):

```toml
[dependencies]
infomeasure = { version = "0.8.0", features = ["gpu"] }        # GPU
# infomeasure = { version = "0.8.0", features = ["parallel"] } # CPU parallelism
# infomeasure = { version = "0.8.0", features = ["gpu", "parallel"] } # both
```

The API is unchanged — the accelerator is selected internally:

```rust
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::GlobalValue;
use ndarray::Array1;

// Identical code with or without `gpu` / `parallel`; only the runtime differs.
let data = Array1::from((0..5000).map(|i| (i as f64 * 0.01).sin()).collect::<Vec<_>>());
let value = Entropy::new_kernel_with_type(data, "gaussian".to_string(), 0.5).global_value();
println!("Gaussian kernel entropy: {value}");
```

`parallel` uses rayon's global pool; bound it (e.g. to reproduce the
single-threaded benchmark track) with `RAYON_NUM_THREADS`:

```bash
RAYON_NUM_THREADS=1 cargo run --release --features parallel
```

See the [Acceleration guide](https://docs.rs/infomeasure/latest/infomeasure/guide/performance/index.html)
for the full selection guidance.

## Feature Status

All core measures from the Python package are implemented across all four
estimation approaches:

| Measure | Discrete | Kernel | Ordinal | k-NN (Exp. Family) |
|---------|----------|--------|---------|--------------------|
| **Entropy** $H(X)$ | ✅ | ✅ | ✅ | ✅ |
| **Joint Entropy** $H(X,Y)$ | ✅ | ✅ | ✅ | ✅ |
| **Conditional Entropy** $H(X\|Y)$ | ✅ | ✅ | ✅ | ✅ |
| **Cross-Entropy** $H_Q(P)$ | ✅[^1] | ✅ | ✅ | ✅ |
| **KLD** $D_{KL}(P\|Q)$ | ✅ | ✅ | ✅ | ✅ |
| **JSD** $JSD(P\|Q)$ | ✅[^2] | ✅ | ✅ | ❌ |
| **MI** $I(X;Y)$ | ✅ | ✅ | ✅ | ✅ |
| **CMI** $I(X;Y\|Z)$ | ✅ | ✅ | ✅ | ✅ |
| **TE** $T_{X \to Y}$ | ✅ | ✅ | ✅ | ✅ |
| **CTE** $T_{X \to Y\|Z}$ | ✅ | ✅ | ✅ | ✅ |

✅ = Implemented | ⚠️ = Via trait (see docs) | ❌ = Not implemented

[^1]: Discrete cross-entropy is available for MLE, Miller-Madow, and Bayesian estimators only.
[^2]: JSD needs a mixture distribution: available for estimators exposing a normalized pmf (discrete MLE, Bayes, shrinkage, ordinal) and for kernel by pooling the samples. Differential/generalized-entropy estimators (Kozachenko-Leonenko, Rényi, Tsallis) are mathematically excluded.

## Statistical Significance

Every mutual-information, conditional-mutual-information, transfer-entropy and
conditional-transfer-entropy estimator, across the discrete, kernel, ordinal and
all four exponential-family (kNN) approaches, supports permutation and bootstrap
significance tests, and every transfer-entropy estimator exposes an *effective*
value (eTE):

```rust
use infomeasure::estimators::stats::{StatisticalTest, StatisticalTestConfig};

let res = mi.statistical_test(&StatisticalTestConfig::permutation(200).seed(1)).unwrap();
println!("p = {:.4}, t = {:.2}", res.p_value, res.t_score);
```

Single-variable entropy is intentionally excluded. See the
[Statistical Tests guide](https://docs.rs/infomeasure/latest/infomeasure/guide/statistical_tests/index.html).

## Documentation

- **[Rust Guide](https://docs.rs/infomeasure/latest/infomeasure/guide/index.html)** — Comprehensive walkthrough of all estimators with mathematical background
- **[API Reference](https://docs.rs/infomeasure)** — Full API documentation with examples
- **[Examples](https://codeberg.org/cbueth/infomeasure-rs/src/branch/main/examples)** — Usage examples

## Rust vs Python

This crate reimplements the [infomeasure Python package](https://github.com/cbueth/infomeasure)
in Rust for users who need:

| Rust (`infomeasure-rs`)                                      | Python (`infomeasure`) |
|--------------------------------------------------------------|---|
| Compile-time type safety via Rust's type system              | Runtime string-based approach selection |
| An order of magnitude faster on average, up to >100× on discrete/ordinal | Flexible, scriptable interface |
| GPU acceleration for kernel and kNN (expfam) estimators      | GPU support via numba |
| Optional CPU multi-threading (rayon) for kernel and kNN estimators | — |
| Compile-time optimized estimator code                        | Runtime dispatch |
| `[dependencies]` in `Cargo.toml`                             | `pip install infomeasure` |

Choose **Rust** if you need maximum performance for production or large-scale analysis.
Choose **Python** if you need rapid prototyping, interactive analysis, or academic flexibility.

Full head-to-head benchmarks — Rust, Python and peer toolkits across all
estimators, sizes and feature flags — are published at
<https://infomeasure.org/benchmarks/> and refreshed each release.
See the [Rust Guide](https://docs.rs/infomeasure/latest/infomeasure/guide/index.html)
for a detailed comparison of the architecture.

## Python Compatibility

This crate maintains functional compatibility with the [infomeasure](https://github.com/cbueth/infomeasure)
Python package, implementing the same measures and estimation approaches, while
providing order-of-magnitude performance improvements.

## Repository Structure

- `src/` - Main source code
  - `estimators/` - Estimation techniques implementations
    - `approaches/` - Specific implementations (discrete, kernel, ...)
    - `traits/` - Shared interfaces for estimators
- `benches/` - Performance benchmarks using Criterion
- `tests/` - Unit and integration tests
- `examples/` - Example usage and demonstrations

## Development Setup

### Prerequisites
- **Rust** 1.70+ (for building)
- **uv** Python package manager (for validation tests)

### Python Environment Setup

The validation tests require a Python environment with `infomeasure` package.
Set it up once before running tests:

```bash
# Create virtual environment in validation crate directory
cd tests/validation_crate
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -r requirements.txt
```

### Running Tests

```bash
# Run all tests (includes Python validation)
cargo test

# Run only Rust unit tests (skip Python validation)
cargo test --lib
```

## Testing and Validation

The project includes a validation crate that compares results with Python implementation to ensure compatibility and correctness.

## Benchmarks

Performance benchmarks are available for different estimation methods:

```bash
cargo bench
```

## Contributing

Contributions welcome! Please feel free to submit a Pull Request.

## Citation

If you use `infomeasure-rs` in your work, please cite the paper:

> Büth, C. M. (2026). *infomeasure-rs: A High-Performance Rust Library for
> Information-Theoretic Measures and Estimators*. *Entropy*, 28(12), 1309.
> <https://doi.org/10.3390/e28121309>

For the software itself or a specific version, cite the archived release via
[Zenodo](https://doi.org/10.5281/zenodo.23477339).

## License

MIT OR Apache-2.0
