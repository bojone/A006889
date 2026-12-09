English | [中文](HARDWARE.md)

# Hardware and Software Environment

## Production hardware

| Item | Actual environment |
|---|---|
| GPU | 8 × NVIDIA H20-3e |
| GPU memory per device | 143771 MiB |
| GPU driver | 580.105.08 |
| CPU | 2 × Intel Xeon Platinum 8575C |
| CPU cores | 96 physical cores, 192 logical CPUs |
| Maximum CPU frequency | 4.0 GHz |
| Memory | 2.0 TiB, no swap configured |
| Architecture | x86_64 |

These are actual values queried from the production environment; H20-3e must not be mislabeled as H100. The CUDA architecture target is `sm_90`.

## Software versions

| Item | Version or configuration |
|---|---|
| Operating system | Ubuntu 22.04.5 LTS |
| Kernel | 5.10.134-16.3.al8.x86_64 |
| CUDA Toolkit | 12.8.93 |
| C++ compiler | g++ 11.4.0 |
| CMake | 3.22.1 |
| Python | 3.12.2 |
| OpenMP | 4.5 |
| GMP | `libgmp.so.10` |

The original work directory used a network filesystem. A checkpoint watcher encountered a transient `Stale file handle` and recovered through bounded retries. Neither CPU inspection nor the mathematical certificate was skipped because of it.

## Usage

The production scan used all 8 GPUs, 12 host threads, and two pipeline slots. Certificate computation used the CPU and substantial memory; direct remainder needs to construct big integers, so its duration cannot simply be interpreted as GPU search time even when GPUs are available.

In a hardware snapshot, all 8 GPUs had approximately 96–98% utilization and SM clocks of 1980 MHz, with no throttling flags observed. That snapshot describes the running state at the time and is not a continuous measurement of every computation stage.

## Portability

The CPU certificate does not require an NVIDIA GPU and can be reproduced in an x86_64 environment with the GMP runtime and OpenMP. The GPU scanner requires a compatible CUDA environment. When using another architecture, `CUDA_ARCHITECTURES`, shared memory, thread configuration, and performance assumptions must be reviewed again.

`results/hardware.json` contains a machine-readable version record.
