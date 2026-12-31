# AccelSpec 0.2.0 release notes

This alpha adds opt-in GPU execution verification and experimental display inventory. PyTorch 2.11.0+cu128 and Warp 1.20.1 passed GPU allocation and computation checks on Windows with an RTX 4050 Laptop GPU. The Windows inventory also identified Intel UHD Graphics. AMD and Linux GPU hardware remain unverified.

Run `accelspec diagnose --verify-gpu` in an environment with AccelSpec and the framework you want to check. The default diagnostic retains a lighter device-enumeration probe. A visible framework GPU stays an unknown execution result until a check runs.

The PyTorch CUDA benchmark now reports GPU-event time and synchronized wall time. The captured 512 × 512 and 1024 × 1024 runs reported mean GPU times of 0.058 ms and 0.381 ms respectively. These measurements describe the small FP32 workloads used by the benchmark.

New manifests use schema 1.1. Version 1.0 manifests remain readable. The Windows and Linux CI matrix checks installation from both the wheel and the source distribution.

TensorFlow and JAX CUDA execution are unverified. AMD and Intel compute validation remains unsupported. See the [support matrix](index.md#support-in-phase-2) for the verified scope.
