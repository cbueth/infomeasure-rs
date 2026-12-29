# Changelog

## [0.8.0](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.8.0) - 2026-12-29

### ❤️ Thanks to all contributors! ❤️

@cbueth

### 💥 Breaking changes

- feat(expfam)!: add runtime Minkowski metric support [[#135](https://codeberg.org/cbueth/infomeasure-rs/pulls/135)]

### ✨ Features

- feat(expfam): add opt-in runtime entropy and cross-entropy API [[#137](https://codeberg.org/cbueth/infomeasure-rs/pulls/137)]

### 📈 Enhancement

- feat(expfam): add seeded runtime noise and generalize Renyi/Tsallis CMI [[#142](https://codeberg.org/cbueth/infomeasure-rs/pulls/142)]
- feat(composite): add fallible JSD API and harden validation [[#140](https://codeberg.org/cbueth/infomeasure-rs/pulls/140)]
- feat(expfam): add runtime TE/CTE API for KSG and Renyi/Tsallis [[#139](https://codeberg.org/cbueth/infomeasure-rs/pulls/139)]
- feat(kernel): add runtime-dimensional kernel measure API [[#133](https://codeberg.org/cbueth/infomeasure-rs/pulls/133)]
- fix(expfam): align Renyi/Tsallis/KL parity with Python [[#134](https://codeberg.org/cbueth/infomeasure-rs/pulls/134)]
- feat(discrete): add borrowed and counts constructors [[#131](https://codeberg.org/cbueth/infomeasure-rs/pulls/131)]

### ⚡ Performance

- perf(kernel): remove redundant Gaussian tree/whitening work and cover rank-reduced GPU parity [[#136](https://codeberg.org/cbueth/infomeasure-rs/pulls/136)]

### 📚 Documentation

- docs: cite published Entropy article in README and crate docs [[#129](https://codeberg.org/cbueth/infomeasure-rs/pulls/129)]
- docs(cff): cite published Entropy article and add Zenodo DOI [[#127](https://codeberg.org/cbueth/infomeasure-rs/pulls/127)]

### 📦️ Dependency

- chore(deps): tidy Cargo.toml dependency manifest [[#130](https://codeberg.org/cbueth/infomeasure-rs/pulls/130)]

### Misc

- fix(expfam): match SciPy Type I zero-radius KSG neighbor counts [[#141](https://codeberg.org/cbueth/infomeasure-rs/pulls/141)]
- feat(expfam): add runtime KSG and Renyi/Tsallis MI/CMI API [[#138](https://codeberg.org/cbueth/infomeasure-rs/pulls/138)]
- fix(kernel): align box and Gaussian parity with Python [[#132](https://codeberg.org/cbueth/infomeasure-rs/pulls/132)]

## [0.7.0](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.7.0) - 2026-11-16

### ❤️ Thanks to all contributors! ❤️

@cbueth

### ✨ Features

- feat(stats): add multi-surrogate effective value [[#123](https://codeberg.org/cbueth/infomeasure-rs/pulls/123)]
- feat(stats): add block and circular-shift surrogates [[#122](https://codeberg.org/cbueth/infomeasure-rs/pulls/122)]

### 📚 Documentation

- docs: correct stale GPU kernel dispatch thresholds [[#125](https://codeberg.org/cbueth/infomeasure-rs/pulls/125)]

## [0.6.0](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.6.0) - 2026-10-15

### ❤️ Thanks to all contributors! ❤️

@cbueth

### ✨ Features

- feat(stats): significance tests for the Rényi, Tsallis and Kozachenko-Leonenko families [[#114](https://codeberg.org/cbueth/infomeasure-rs/pulls/114)]
- feat(stats): significance tests for discrete CMI and transfer entropy [[#113](https://codeberg.org/cbueth/infomeasure-rs/pulls/113)]
- feat(stats): significance tests for discrete mutual information [[#112](https://codeberg.org/cbueth/infomeasure-rs/pulls/112)]
- feat(stats): significance tests for the KSG and ordinal families, effective value, and confidence-interval validation [[#111](https://codeberg.org/cbueth/infomeasure-rs/pulls/111)]
- feat(stats): permutation/bootstrap significance tests and effective value [[#109](https://codeberg.org/cbueth/infomeasure-rs/pulls/109)]

### ⚡ Performance

- perf(stats): prepare kernel marginal densities for resampling [[#120](https://codeberg.org/cbueth/infomeasure-rs/pulls/120)]
- perf(stats): prepare resamples for discrete CMI, TE and CTE [[#119](https://codeberg.org/cbueth/infomeasure-rs/pulls/119)]
- perf(stats): prepare resamples by caching permutation-invariant marginals [[#117](https://codeberg.org/cbueth/infomeasure-rs/pulls/117)]
- perf(stats): parallelise resamples with order-independent per-draw seeding [[#115](https://codeberg.org/cbueth/infomeasure-rs/pulls/115)]

### 📚 Documentation

- docs(stats): document test coverage, effective-value signature and parallelism [[#118](https://codeberg.org/cbueth/infomeasure-rs/pulls/118)]

### Misc

- test(stats): cross-check significance tests against Python [[#121](https://codeberg.org/cbueth/infomeasure-rs/pulls/121)]
- test(stats): cross-check resampling against explicit rebuilds [[#116](https://codeberg.org/cbueth/infomeasure-rs/pulls/116)]
- ci(docker): avoid GCC 14 vectorizer ICE when compiling OpenBLAS [[#110](https://codeberg.org/cbueth/infomeasure-rs/pulls/110)]
- chore(release): bump Cargo.lock during release preparation [[#107](https://codeberg.org/cbueth/infomeasure-rs/pulls/107)]

## [0.5.1](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.5.1) - 2026-10-02

### ❤️ Thanks to all contributors! ❤️

@cbueth

### Misc

- ci(test): stable PRs, GPU-offloaded parallel suite, beta nightly [[#106](https://codeberg.org/cbueth/infomeasure-rs/pulls/106)]
- ci(bench): pin Bencher CLI to the API server, lower extended size floor [[#105](https://codeberg.org/cbueth/infomeasure-rs/pulls/105)]
- chore(te): expose infallible `LocalValues` for discrete and ordinal estimators [[#102](https://codeberg.org/cbueth/infomeasure-rs/pulls/102)]

## [0.5.0](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.5.0) - 2026-09-30

### ❤️ Thanks to all contributors! ❤️

@cbueth

### ✨ Features

- feat: Add KLD and JSD as first-class composite measures [[#97](https://codeberg.org/cbueth/infomeasure-rs/pulls/97)]

### 📚 Documentation

- docs: point links and metadata at infomeasure.org [[#100](https://codeberg.org/cbueth/infomeasure-rs/pulls/100)]

### ⚡ Performance

- perf: Close the discrete-MI gap vs `logp`; add logp/entropium to the alphabet sweep [[#99](https://codeberg.org/cbueth/infomeasure-rs/pulls/99)]

### Misc

- bench(packages): add logp + entropium collectors and excluded Rust crates [[#96](https://codeberg.org/cbueth/infomeasure-rs/pulls/96)]

## [0.4.1](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.4.1) - 2026-09-27

### ❤️ Thanks to all contributors! ❤️

@cbueth

### ⚡ Performance

- perf(te): build constant-lag embeddings without zero-init [[#95](https://codeberg.org/cbueth/infomeasure-rs/pulls/95)]
- perf(ksg): parallelise the kNN phases with rayon [[#93](https://codeberg.org/cbueth/infomeasure-rs/pulls/93)]
- perf(gpu): device-aware dispatch gates [[#92](https://codeberg.org/cbueth/infomeasure-rs/pulls/92)]
- perf(kernel): parallelise the CPU density loops behind an opt-in `parallel` feature [[#86](https://codeberg.org/cbueth/infomeasure-rs/pulls/86)]
- bench(gpu): sparse GPU overlay for the kernel estimators [[#85](https://codeberg.org/cbueth/infomeasure-rs/pulls/85)]
- bench(alphabet): discrete alphabet-scaling benchmark family + site view [[#84](https://codeberg.org/cbueth/infomeasure-rs/pulls/84)]
- perf(discrete): dense direct discrete CMI/TE/CTE, multi-MI, and known-alphabet builder [[#83](https://codeberg.org/cbueth/infomeasure-rs/pulls/83)]
- perf(nsb): count histogram, fused quadrature, global adaptive integrator [[#82](https://codeberg.org/cbueth/infomeasure-rs/pulls/82)]
- perf(discrete): close the JIDT gap on the discrete estimators [[#79](https://codeberg.org/cbueth/infomeasure-rs/pulls/79)]

### 🐛 Bug Fixes

- fix(gpu): bound discrete histogram buffers by the adapter limits [[#90](https://codeberg.org/cbueth/infomeasure-rs/pulls/90)]

### Misc

- ci(bench): track the GPU crossover on every benchmark run [[#91](https://codeberg.org/cbueth/infomeasure-rs/pulls/91)]
- feat(gpu): dense expfam kNN tier [[#88](https://codeberg.org/cbueth/infomeasure-rs/pulls/88)]

## [0.4.0](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.4.0) - 2026-09-11

### ❤️ Thanks to all contributors! ❤️

@cbueth

### 💥 Breaking changes

- refactor(kernel)!: remove fast_exp feature flag [[#54](https://codeberg.org/cbueth/infomeasure-rs/pulls/54)]

### 📚 Documentation

- docs: add Use of AI section to contributing guidelines [[#71](https://codeberg.org/cbueth/infomeasure-rs/pulls/71)]

### ⚡ Performance

- perf(discrete): single-pass fused MLE construction for TE/CTE [[#70](https://codeberg.org/cbueth/infomeasure-rs/pulls/70)]
- perf: improve `te_slicing` embedding [[#69](https://codeberg.org/cbueth/infomeasure-rs/pulls/69)]
- perf: add profiling infra [[#68](https://codeberg.org/cbueth/infomeasure-rs/pulls/68)]
- perf(ksg): exact sorted-window marginal counting [[#65](https://codeberg.org/cbueth/infomeasure-rs/pulls/65)]
- perf(gpu): batch multi-space density dispatches into one round-trip [[#66](https://codeberg.org/cbueth/infomeasure-rs/pulls/66)]
- perf(kernel): reuse kiddo squared distances in whitened Gaussian hot path [[#63](https://codeberg.org/cbueth/infomeasure-rs/pulls/63)]
- feat(gpu): adaptive CPU/GPU dispatch gates with per-machine overrides [[#64](https://codeberg.org/cbueth/infomeasure-rs/pulls/64)]
- perf(nsb): adaptive Gauss-Kronrod integration and Brent root-finding [[#61](https://codeberg.org/cbueth/infomeasure-rs/pulls/61)]
- perf(gpu): return density directly + compact point layout [[#58](https://codeberg.org/cbueth/infomeasure-rs/pulls/58)]
- perf(gpu): shared wgpu context + whitened Gaussian shader [[#57](https://codeberg.org/cbueth/infomeasure-rs/pulls/57)]
- perf(ksg): count-only marginal queries via kiddo visit [[#53](https://codeberg.org/cbueth/infomeasure-rs/pulls/53)]
- perf(kernel): count-only box kernel query via kiddo visit [[#52](https://codeberg.org/cbueth/infomeasure-rs/pulls/52)]
- perf(kernel): mean-centered whitening transform for the Gaussian density [[#51](https://codeberg.org/cbueth/infomeasure-rs/pulls/51)]
- perf(kernel): store Cholesky factor flat for cache-friendly Mahalanobis [[#49](https://codeberg.org/cbueth/infomeasure-rs/pulls/49)]
- perf(discrete): use FxHashMap and packed u128 joint keys [[#48](https://codeberg.org/cbueth/infomeasure-rs/pulls/48)]
- perf(ordinal): hoist factorial table + slice indexing in symbolization [[#47](https://codeberg.org/cbueth/infomeasure-rs/pulls/47)]
- perf(ksg): skip sorting + adaptive result capacity on within queries [[#46](https://codeberg.org/cbueth/infomeasure-rs/pulls/46)]

### 📦️ Dependency

- chore(deps): bump kiddo from 6.0.0 to 6.0.1 [[#45](https://codeberg.org/cbueth/infomeasure-rs/pulls/45)]

### Misc

- ci(release): support squash-merge release messages and publish 0.4.0 [[#73](https://codeberg.org/cbueth/infomeasure-rs/pulls/73)]
- chore(release): bump breaking changes to minor while pre-1.0 [[#72](https://codeberg.org/cbueth/infomeasure-rs/pulls/72)]
- perf(bench): slim the bias-corrected discrete benchmark sweep [[#67](https://codeberg.org/cbueth/infomeasure-rs/pulls/67)]
- fix(ansb): once-per-process stderr warnings and validity-regime threshold [[#62](https://codeberg.org/cbueth/infomeasure-rs/pulls/62)]
- test(gpu): CPU-vs-GPU parity for kernel MI/TE/CMI/CTE [[#60](https://codeberg.org/cbueth/infomeasure-rs/pulls/60)]
- ci(gpu): GPU test pipeline + self-hosted runner label separation [[#59](https://codeberg.org/cbueth/infomeasure-rs/pulls/59)]
- fix(kernel): remove unused capacity/i left by visit-fusion merge [[#56](https://codeberg.org/cbueth/infomeasure-rs/pulls/56)]
- ci(release): auto-bump version refs in README and lib.rs on release [[#55](https://codeberg.org/cbueth/infomeasure-rs/pulls/55)]
- ci(bench): add Bencher report PR comment [[#50](https://codeberg.org/cbueth/infomeasure-rs/pulls/50)]
- ci: migrate from CodSpeed to Bencher Cloud Free [[#44](https://codeberg.org/cbueth/infomeasure-rs/pulls/44)]
- docs(release): clarify release trigger in release workflow comment [[#42](https://codeberg.org/cbueth/infomeasure-rs/pulls/42)]

## [0.3.0](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.3.0) - 2026-08-08

### ❤️ Thanks to all contributors! ❤️

@cbueth

### 📈 Enhancement

- Migrate from kiddo `v5` to `v6.0.0-alpha.1` [[#39](https://codeberg.org/cbueth/infomeasure-rs/pulls/39)]
- enh: Adjust GPU fallback thresholds per device benchmarks [[#37](https://codeberg.org/cbueth/infomeasure-rs/pulls/37)]

### 📚 Documentation

- fix: validate CITATION.cff against CFF 1.2.0 schema for Zenodo [[#34](https://codeberg.org/cbueth/infomeasure-rs/pulls/34)]
- feat: Add benchmarks and runtime visualisation [[#10](https://codeberg.org/cbueth/infomeasure-rs/pulls/10)]

### Misc

- Release 0.3.0 [[#35](https://codeberg.org/cbueth/infomeasure-rs/pulls/35)]
- ci: Run lint/test on self-hosted agent with persistent cargo cache and slim image [[#40](https://codeberg.org/cbueth/infomeasure-rs/pulls/40)]
- perf: Add Codspeed benchmarks [[#36](https://codeberg.org/cbueth/infomeasure-rs/pulls/36)]
- fix: Restore `skipCommitsWithoutPullRequest` and enable `commentOnReleasedPullRequests` [[#32](https://codeberg.org/cbueth/infomeasure-rs/pulls/32)]

## [0.3.0-beta.1](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.3.0-beta.1) - 2026-06-24

### Thanks to all contributors!

@cbueth

### ✨ Features

- **New `pub mod guide`**: Complete documentation guide system with 16 submodules covering all measures (estimator selection, usage scenarios, mathematical theory, references) — ~2600 lines of new documentation
- **New `doc_snippets!` macro** (`doc_macros.rs`): Shared infrastructure for consistent mathematical formula rendering across all estimators
- **Estimator API documentation overhaul**: Full mathematical theory docs with KaTeX rendering added to:
  - `entropy.rs` (+278 lines): Relationship to MI, KL-divergence, JSD; complete estimator examples
  - `mutual_information.rs` (+401 lines): Facade API docs with formulas for all MI variants
  - `transfer_entropy.rs` (+357 lines): Facade API docs with TE/CTE theory and examples
- **Module-level theory documentation** for all approach modules:
  - `expfam/renyi.rs`: Rényi α-entropy theory with kNN estimation formulas
  - `expfam/tsallis.rs`: Tsallis q-entropy theory with kNN estimation formulas
  - `kernel/mod.rs`: KDE theory with bandwidth/kernel selection guidance
  - `ordinal/mod.rs`: Permutation entropy theory with symbolization explanation
  - `traits.rs`: Full trait hierarchy documentation with mathematical notation
- **Transfer entropy slicing** (`te_slicing.rs`): Refactored and expanded TE observation slicing utilities (+192 lines)
- **Cross-reference system**: `references.rs` guide page with citations for all referenced papers

### 📚 Documentation

- docs: Proofread all doc pages [[#15](https://codeberg.org/cbueth/infomeasure-rs/pulls/15)]
- docs: Move macro dimension documentation [[#11](https://codeberg.org/cbueth/infomeasure-rs/pulls/11)]
- docs: Add guides for facade/ crate usage and estimator selection [[#9](https://codeberg.org/cbueth/infomeasure-rs/pulls/9)]
- docs: improve guide cross-references and measure relationships ([7deeaad](https://codeberg.org/cbueth/infomeasure-rs/src/commit/7deeaad4650571ad50829e5c93709dbfd6e8bfb7))
- docs: expand `Conditional TE` and `Transfer Entropy` guides with detailed examples ([61b042b](https://codeberg.org/cbueth/infomeasure-rs/src/commit/61b042bec967a4bee0240b9ef16d25d4b34108de))
- docs: add Mutual Information guide and module references ([81cc96b](https://codeberg.org/cbueth/infomeasure-rs/src/commit/81cc96bc032ab41c3d40e7a6c69a10236fe34347))
- docs: extend guides with documentation for `TransferEntropy` and `MutualInformation` ([e3903fc](https://codeberg.org/cbueth/infomeasure-rs/src/commit/e3903fc596becd4535c11f7e4bd1a04461fc359e))
- docs: guides for entropy and transfer entropy, ... ([01c301f](https://codeberg.org/cbueth/infomeasure-rs/src/commit/01c301f530b8364297994b56e5747c6989bf6986))
- docs(WIP): add guides for facade/ crate usage and estimator selection ([6f359e8](https://codeberg.org/cbueth/infomeasure-rs/src/commit/6f359e8dfdbdad62ed590187d5c6a1f887df6324))

## [0.2.0-beta.1](https://codeberg.org/cbueth/infomeasure-rs/releases/tag/0.2.0-beta.1) - 2026-03-16

### ❤️ Thanks to all contributors! ❤️

@cbueth

### 📈 Enhancement

- ci: Add container CI caching [[#5](https://codeberg.org/cbueth/infomeasure-rs/pulls/5)]

### 📦️ Dependency

- fix: Cleanup unused dependencies and CI configurations [[#7](https://codeberg.org/cbueth/infomeasure-rs/pulls/7)]
- chore: Update dependencies [[#6](https://codeberg.org/cbueth/infomeasure-rs/pulls/6)]

## [0.1.0-alpha.1] - 2026-01-17

### 🚀 Major Features Added

#### Core Estimators
- **Discrete Entropy**: 11+ bias-corrected methods (MLE, Miller-Madow, NSB, ANSB, etc.)
- **Kernel Density Estimation**: Continuous data support with Box and Gaussian kernels
- **Ordinal Pattern Analysis**: Time series entropy with ordinal pattern methods
- **Exponential Family**: k-NN based entropy with Rényi and Tsallis generalisations
- **Kozachenko-Leonenko**: Differential entropy estimator for continuous data

#### Advanced Information Measures
- **Mutual Information**: Discrete and kernel-based MI estimators
- **Transfer Entropy**: Discrete and kernel-based TE estimators
- **Conditional Variants**: CMI and CTE estimators for conditional analysis
- **Joint Entropy**: Multi-variable entropy estimation
- **Cross Entropy**: Divergence measures between distributions

#### Performance & Architecture
- **GPU Acceleration**: Optional GPU support for large datasets
- **Factory Pattern**: Consistent API with trait-based result extraction
- **Global/Local Values**: Unified interface for entropy and local entropy estimates

---

### Migration from 0.0.x to 0.1.0
- **Breaking**: `simd` feature flag removed
- **Breaking**: `GlobalValue` and `LocalValues` refactored across all estimators
- **Added**: Comprehensive Python parity test suite
- **Improved**: GPU acceleration with automatic fallback
- **Enhanced**: Documentation with mathematical notation


---

## [0.0.11] - 2026-01-17

### 2026-01-17 - Final Alpha Release & CI Migration
- **CI**: Migrated from `micromamba` to `uv` for Python validation
  - Lock Contention: Eliminated micromamba parallel execution bottlenecks
  - Environment Detection: Improved cross-platform compatibility for Python virtual environments
- **Testing**: Added `verbose_println!` macro for reduced test logging
- **Linting**: Added conditional GPU-specific annotations
- **Refactoring**: Centralized benchmark outputs in `internal/` directory
- **Documentation**: Expanded module-level and struct-level documentation

### 2026-01-16 - CI/CD Pipeline Refinement
- **CI**: Removed `fast_exp` from feature matrix due to accuracy degradation
- **CI**: Enforced documentation warnings in lint pipeline
- **CI**: Fixed shell hook evaluation and updated dependencies
- **Breaking**: Removed `simd` feature flag and associated code

### 2026-01-15 - Testing Infrastructure
- **CI**: Added comprehensive CI pipeline (build, test, lint, doc generation)
- **Documentation**: Extended docstrings for `NdDataset`
- **Linting**: Enabled clippy with comprehensive rules

### 2026-01-14 - License & Compliance
- **Legal**: Added SPDX license identifiers across all source files
- **Development**: Added pre-commit hooks and REUSE compliance

### 2026-01-13 - Core Estimator Implementation Day
- **🎯 Major Release**: Complete implementation of all core estimators
  - **Kernel MI/TE**: Added `KernelMutualInformation`, `KernelTransferEntropy`, `KernelConditionalMutualInformation`, `KernelConditionalTransferEntropy`
  - **Factory Macros**: Added `new_kernel_te`, `new_kernel_cte`, `new_kernel_mi`, `new_kernel_cmi` macros
  - **Facade Pattern**: Unified interface for discrete and kernel-based estimators
  - **Global/Local Values**: Refactored all estimators to use `GlobalValue` and `LocalValues`
  - **Python Parity**: Comprehensive validation against infomeasure Python package
  - **MI/TE Estimators**: Complete discrete mutual information and transfer entropy estimators
  - **Testing**: Added parity tests for all discrete MI/TE estimators

### 2026-01-12 - Joint & Cross Entropy
- **Features**: Added `JointEntropy` and `CrossEntropy` traits
- **Implementation**: Joint entropy support for all discrete estimators
- **Ordinal**: Implemented joint and cross entropy for ordinal patterns
- **Testing**: Added comprehensive tests for joint entropy and cross entropy
- **Performance**: Improved `symbolize_series_u64` and Lehmer code computation

### 2026-01-09 - Ordinal & Utility Improvements
- **Ordinal**: Added ordinal joint and cross entropy estimators
- **Utilities**: Enhanced `argsort` functionality and joint code space reduction
- **Documentation**: Integrated KaTeX support for LaTeX rendering
- **Testing**: Added unit tests for Lehmer code and related utilities

---

## [0.0.4] - 2025-10-05

### 2025-10-05 - Legacy Cleanup
- **Cleanup**: Removed legacy symbolisation function
- **Fix**: Added KL entropy and improved tests, fixed expfam and ordinal tests

---

## [0.0.3] - 2025-09-21

### 2025-09-21 - Exponential Family Estimators
- **Major Feature**: Added exponential-family (kNN-based) entropy estimators
- **Extension**: Implemented additional discrete entropy estimators
- **Testing**: Comprehensive Python parity validation for new estimators

---

## [0.0.2] - 2025-07-19

### 2025-07-19 - GPU Acceleration & Testing
- **🚀 GPU Feature**: Implemented GPU-accelerated kernel entropy estimation
- **Performance**: Significant speedup for large datasets (500+ samples)
- **Testing**: Centralized test utilities into `test_helpers`
- **Usability**: Made CPU fallback less verbose and improved benchmarks

---

## [0.0.1] - 2025-07-13

### 2025-07-13 - Project Foundation
- **🎉 Initial Release**: First implementation of infomeasure-rs library
- **Python Interface**: Initial Python parity validation framework using `micromamba`
- **Architecture**: Established core trait system and estimator patterns
