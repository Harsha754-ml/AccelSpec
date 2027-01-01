# Changelog

## Unreleased

- Added versioned TOML workload profiles through `validate --profile` and the Python SDK. Profiles combine with explicit requirements and use the existing GPU consent rules.

- Added workload validation to the CLI and Python SDK for required framework probes, GPU visibility, and recorded GPU correctness results.
- Documented preflight and report artifacts for CPU-only hosted CI and self-hosted GPU runners.
- Fixed NVIDIA CSV parsing for quoted GPU names containing commas when spaces follow a delimiter. A synthetic padded CSV row reproduced the dropped device; the multiple-GPU fixture now covers it.

## 0.2.0 — prepared for release

- Added opt-in GPU execution checks for PyTorch and NVIDIA Warp. Device visibility and verified execution now produce separate findings.
- Added experimental AMD and Intel display inventory for Windows and Linux. This inventory does not establish compute compatibility.
- Added CUDA-event timing, synchronized wall time, and a result check to the bounded PyTorch matrix-multiplication benchmark.
- Introduced manifest schema 1.1, with support for reading schema 1.0 manifests. Comparisons distinguish absent keys from explicit null values.
- Hardened executable discovery, worker output handling, report redaction, and package file selection.
- Verified PyTorch and Warp GPU execution on an RTX 4050 Laptop GPU and Windows Intel UHD display inventory. Added clean wheel and source distribution checks to CI.

## 0.1.0 — local baseline

- Added system and NVIDIA diagnostics, separate driver and CUDA compiler reporting, optional framework probes, and compatibility findings.
- Added the Python SDK, command-line interface, manifest comparison, JSON/Markdown/HTML reports, and opt-in PyTorch CUDA benchmarking.
