# PGC-6: CUDA Memory Optimization

> **Course:** Parallel and GPU Computing (PGC)  
> **Author:** Humera  
> **USN:** `01FE24BCI114`  
> **Experiment:** Coalesced and uncoalesced matrix transpose, shared-memory padding, and naive matrix multiplication

---

## Table of Contents

- [1. Aim and Objectives](#1-aim-and-objectives)
- [2. Concepts](#2-concepts)
  - [2.1 Global-memory coalescing](#21-global-memory-coalescing)
  - [2.2 Matrix transpose](#22-matrix-transpose)
  - [2.3 Shared memory and padding](#23-shared-memory-and-padding)
  - [2.4 Naive matrix multiplication](#24-naive-matrix-multiplication)
  - [2.5 Timing and performance metrics](#25-timing-and-performance-metrics)
- [3. Hardware and Software Setup](#3-hardware-and-software-setup)
- [4. Program Overview](#4-program-overview)
  - [4.1 Uncoalesced transpose](#41-uncoalesced-transpose)
  - [4.2 Coalesced transpose](#42-coalesced-transpose)
  - [4.3 Naive matrix multiplication](#43-naive-matrix-multiplication)
  - [4.4 Verification](#44-verification)
- [5. Build and Execution](#5-build-and-execution)
- [6. Experimental Results](#6-experimental-results)
  - [6.1 Transpose runs](#61-transpose-runs)
  - [6.2 Padding comparison](#62-padding-comparison)
  - [6.3 Matrix multiplication](#63-matrix-multiplication)
- [7. Performance Analysis](#7-performance-analysis)
- [8. Observation and Comparison](#8-observation-and-comparison)
- [9. Conclusion](#9-conclusion)
- [10. Troubleshooting](#10-troubleshooting)
- [11. Project Structure](#11-project-structure)

---

## 1. Aim and Objectives

The aim of this experiment is to study how the global-memory access pattern of a CUDA kernel affects performance. A matrix transpose is used to compare a direct, uncoalesced access pattern with a shared-memory implementation that provides coalesced global reads and writes. The experiment also measures a baseline naive matrix multiplication kernel.

### Objectives

1. Explain how adjacent CUDA threads access global memory and why coalescing matters.
2. Implement and compare uncoalesced and coalesced matrix-transpose kernels.
3. Use a shared-memory tile to reorganize matrix elements during transpose.
4. Examine how adding one padding column to a shared-memory tile can reduce bank conflicts.
5. Measure GPU kernel time with CUDA events and calculate speedup, bandwidth, and GFLOPS.
6. Verify transpose and matrix multiplication results.

---

## 2. Concepts

### 2.1 Global-memory coalescing

CUDA executes threads in groups called **warps**. On NVIDIA GPUs, a warp contains 32 threads. When threads in a warp access nearby addresses, the hardware can combine their requests into a small number of global-memory transactions. This is called **coalesced access**.

If the addresses are far apart, the requests may require more transactions. Some transferred data may not be used, reducing effective memory bandwidth. A kernel can therefore run more slowly even when it performs the same number of calculations.

| Access pattern | Addresses requested by neighboring threads | Expected effect |
|---|---|---|
| Coalesced | Consecutive or nearby memory locations | Fewer memory transactions; better bandwidth use |
| Uncoalesced | Locations separated by a large stride | More memory transactions; lower effective bandwidth |

### 2.2 Matrix transpose

For a row-major matrix `A`, the element at row `r`, column `c` is stored at:

```text
A[r][c] = A[r * N + c]
```

A transpose writes each element to the opposite row and column:

```text
B[c][r] = A[r][c]
```

The input read can be contiguous across a warp while the output write is strided. A direct transpose therefore has a memory-access problem on one side of the operation. The experiment compares that implementation with one that stages data in shared memory and swaps the tile coordinates before writing.

### 2.3 Shared memory and padding

Shared memory is an on-chip memory space shared by threads in a block. A transpose kernel can first load a tile from global memory in a coalesced pattern, synchronize the block, and then read the tile in transposed order for coalesced output writes.

The project uses a tile declaration equivalent to:

```cpp
__shared__ float tile[TILE][TILE + 1];
```

The extra column is **padding**. Without it, accesses down a tile column can map repeatedly to the same shared-memory bank. The added column changes the row stride and can reduce bank conflicts. The padding does not change the matrix dimensions or add useful matrix values; it changes the shared-memory layout used by the block.

`__syncthreads()` is required between loading the tile and reading it in the transposed order. It ensures that the block's shared-memory writes are complete before its threads consume the tile.

### 2.4 Naive matrix multiplication

For matrices `A` and `B`, multiplication computes:

```text
C[row][col] = sum(A[row][k] * B[k][col]) for k = 0 ... N-1
```

In the naive kernel, one thread computes one output element of `C`. It loops over all `k` values and reloads operands from global memory. This is a useful correctness and performance baseline, but it does not tile `A` and `B` in shared memory to reuse values across threads. It is therefore expected to make less efficient use of memory than an optimized tiled matrix multiplication.

### 2.5 Timing and performance metrics

Kernel launches are asynchronous with respect to the host. Timing only the launch call on the CPU would not measure the full GPU execution. This experiment uses CUDA events, synchronizes the stop event, and averages repeated launches after a warm-up.

The reported metrics use these formulas:

```text
Speedup = uncoalesced transpose time / coalesced transpose time

Transpose bandwidth (GB/s) = 2 * matrix bytes / time in seconds / 10^9

Matrix multiplication throughput (GFLOPS) = 2 * N^3 / time in seconds / 10^9
```

The transpose bandwidth estimate counts one read and one write for each matrix element. The matrix multiplication operation count counts one multiply and one add per loop iteration.

---

## 3. Hardware and Software Setup

### System configuration used for the recorded results

| Component | Details |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU memory | 16 GB |
| Driver | 617.42 |
| CUDA Toolkit | 13.4 |
| NVCC compiler | 13.4.92 |
| Platform | Windows |
| Language | CUDA C/C++ |

The PDF lab manual also describes running the experiment on a Linux machine or Google Colab with a GPU runtime. Timings will differ across GPU models, driver versions, clocks, and system configurations. The results in this README are the measurements recorded for the hardware listed above.

![gpu_info.png - GPU information](screenshots/screenshots/gpu_info.png)

*Figure: `gpu_info.png` - GPU information.*

![cuda_version.png - CUDA version](screenshots/screenshots/cuda_version.png)

*Figure: `cuda_version.png` - CUDA Toolkit and NVCC version.*

### Verify the CUDA installation

Open a terminal where the CUDA Toolkit is available and check the GPU and compiler:

```powershell
nvidia-smi
nvcc --version
```


`nvidia-smi` displays the detected GPU and driver information. 
`nvcc --version` reports the CUDA compiler version. If either command is unavailable, check that the NVIDIA driver and CUDA Toolkit are installed and that their executable directories are on `PATH`.

---

## 4. Program Overview

The implementation is in [`exp6.cu`](src/exp6.cu). It contains two transpose kernels, one naive matrix multiplication kernel, CUDA-event timing code, result checks, and host-side setup and cleanup.

### 4.1 Uncoalesced transpose

The uncoalesced kernel assigns threads to matrix coordinates and writes the transposed element directly to global memory. In the row-major output, neighboring threads can write locations separated by the matrix stride. Those writes are not coalesced efficiently, which increases memory transactions.

### 4.2 Coalesced transpose

The coalesced kernel uses a `TILE` by `TILE + 1` shared-memory tile. Threads load the input tile, synchronize, exchange the block's row and column roles, then write the transposed tile. This lets the kernel access global memory contiguously during both the read and write phases. The extra shared-memory column helps avoid bank conflicts during the transposed tile read.

### 4.3 Naive matrix multiplication

The matrix multiplication kernel launches a two-dimensional grid of blocks. Each valid thread calculates one output element by iterating over the inner dimension. For the recorded configuration, the matrix size is 1024 × 1024 and each input matrix contains ones, so each output element should equal 1024.

### 4.4 Verification

The transpose uses a 4096 × 4096 matrix, a 32 × 32 thread block, and averages 20 timed launches after a warm-up. Matrix multiplication uses a 1024 × 1024 matrix, a 16 × 16 thread block, and averages 5 timed launches after a warm-up. The program checks each transpose against the expected transposed input and checks every multiplication output against the expected value. The recorded matrix multiplication result passed verification, with `C[0][0] = 1024.0`.

---

## 5. Build and Execution

Run these commands from the project root folder, which contains `README.md`, `figures`, `screenshots`, and `src`.

### Compile on Windows

```powershell
nvcc -O2 -o exp6.exe src/exp6.cu
```

### Run on Windows

```powershell
.\exp6.exe
```

The equivalent compile and run commands on Linux or a Colab GPU runtime are:

```bash
nvcc -O2 -o exp6 src/exp6.cu
./exp6
```

The program queries and prints the GPU name, executes the transpose and matrix multiplication measurements, prints verification results and summary timings, and releases allocated GPU and host memory.

### Recommended measurement procedure

1. Confirm that a CUDA-capable GPU is visible to the system.
2. Compile the program with NVCC.
3. Run it and record the GPU model and all printed measurements.
4. Repeat the run at least three times under similar conditions.
5. Compare repeated measurements; the first run may include additional initialization overhead.
6. Use the same matrix dimensions and build settings when comparing implementations.

---

## 6. Experimental Results

### 6.1 Transpose runs

The following three runs were recorded for the matrix transpose experiment:

| Run | Uncoalesced (ms) | Coalesced (ms) | Speedup |
|---:|---:|---:|---:|
| 1 | 0.797 | 0.414 | 1.93× |
| 2 | 0.798 | 0.414 | 1.93× |
| 3 | 0.798 | 0.412 | 1.94× |

The transpose matrix size is 4096 × 4096. The speedup is the uncoalesced time divided by the coalesced time. For example, `0.797 / 0.414` is approximately `1.93`.

![Transpose performance graph](figures/comparison_graph.png)

*Figure: `figures/comparison_graph.png` shows uncoalesced and coalesced transpose times across the three runs.*

### Run screenshots

The following screenshots show the console output for each recorded run:

![run1.png - Run 1 output](screenshots/screenshots/run1.png)

*Figure: `run1.png` - Run 1 screenshot.*

![run2.png - Run 2 output](screenshots/screenshots/run2.png)

*Figure: `run2.png` - Run 2 screenshot.*

![run3.png - Run 3 output](screenshots/screenshots/run3.png)

*Figure: `run3.png` - Run 3 screenshot.*

### 6.2 Padding comparison

| Shared-memory layout | Coalesced time | Bandwidth | Speedup vs. uncoalesced baseline |
|---|---:|---:|---:|
| With padding | 0.412 ms | 325.5 GB/s | 1.93× |
| Without padding | 0.546 ms | 245.8 GB/s | 1.46× |

Padding improved the measured coalesced transpose time and bandwidth in this experiment. These values are the measurements recorded for the project and may vary on another GPU or with different test conditions.

![Padding impact graph](figures/Padding%20Comparison.png)

*Figure: igures/Padding Comparison.png compares transpose execution time and bandwidth with and without shared-memory padding.*

![padding_comparison.png - Padding comparison](screenshots/screenshots/padding_comparison.png)

*Figure: `padding_comparison.png` - Padding comparison screenshot.*

### 6.3 Matrix multiplication

| Measure | Result |
|---|---:|
| Matrix dimensions | 1024 × 1024 |
| Average execution time | 1.403 ms |
| Performance | 1530.8 GFLOPS |
| Verification | PASS |
| `C[0][0]` | 1024.0 |

Because both input matrices are initialized with ones, every output element is the sum of 1024 products of `1.0 × 1.0`, so the expected output value is 1024. The verification passed.

> **About sample values:** The PDF manual includes illustrative sample output from a Tesla T4 GPU and explicitly notes that absolute timings vary. The tables above contain the results recorded for the RTX 5060 Ti listed in the setup section, rather than the manual's illustrative T4 values.

---

## 7. Performance Analysis

### Why the coalesced transpose is faster

The uncoalesced implementation makes neighboring threads access output addresses with a large stride. The hardware must service those scattered requests with more memory transactions. The coalesced implementation stages a tile in shared memory, then writes it in a transposed arrangement so neighboring threads access adjacent global-memory locations. The reduction in inefficient global-memory transactions explains the speedup observed in the runs.

### Effect of padding

The padded shared-memory layout measured 0.412 ms compared with 0.546 ms without padding. The corresponding bandwidth increased from 245.8 GB/s to 325.5 GB/s. The extra column changes the shared-memory stride and reduces the bank conflicts that can occur when threads read down a column of the tile.

### Matrix multiplication baseline

The naive multiplication produced the correct result and reached 1530.8 GFLOPS for the recorded 1024 × 1024 case. Each thread reloads elements from global memory as it computes one output value. A tiled implementation could stage submatrices in shared memory and reuse those values across multiple output calculations. This experiment uses the naive version as a baseline and does not claim it is the fastest possible matrix multiplication algorithm.

### Interpreting timing results

GPU timings can change with GPU clocks, thermal state, other GPU workloads, driver behavior, and the exact compiler build. Use repeated measurements and compare the pattern across implementations. The central observation in this experiment is the consistent advantage of the coalesced transpose in the recorded runs.

---

## 8. Observation and Comparison

| Kernel or method | Memory behavior | Verification / observation |
|---|---|---|
| Uncoalesced transpose | Direct global-memory transpose; strided accesses in one phase | Correct output; slower in the recorded runs |
| Coalesced transpose | Shared-memory tile with coalesced global reads and writes | Correct output; approximately 1.93× speedup in the recorded measurements |
| Coalesced transpose with padding | Padded shared-memory tile (`TILE + 1`) | Improved measured time and bandwidth compared with the unpadded version |
| Naive matrix multiplication | One output per thread; repeated global-memory operand loads | Verification passed; 1530.8 GFLOPS for the recorded case |

---

## 9. Conclusion

This experiment showed that the order in which GPU threads access memory can substantially affect kernel performance. The direct transpose was slower because it generated less efficient, strided global-memory accesses. Loading a tile into shared memory and writing it in transposed order enabled coalesced access on both sides of the transpose and delivered about a 1.93× speedup in the recorded runs.

Adding a padding column to the shared-memory tile improved the measured transpose time and bandwidth, consistent with fewer shared-memory bank conflicts. The naive matrix multiplication completed successfully and passed verification, while illustrating how repeated global-memory loads limit data reuse. Overall, the experiment connects memory layout, coalescing, shared-memory organization, synchronization, correctness checks, and measured GPU performance.

---

## 10. Troubleshooting

| Problem | Likely cause | Suggested action |
|---|---|---|
| `nvcc` is not recognized | CUDA Toolkit is missing or its `bin` directory is not on `PATH` | Install the CUDA Toolkit and open a terminal configured for NVCC, such as the x64 Native Tools Command Prompt on Windows |
| No CUDA-capable device is detected | Driver issue, unsupported system, or GPU runtime not enabled | Check `nvidia-smi`; in Colab, select a GPU runtime |
| CUDA runtime error during execution | Invalid device call, insufficient resources, or a launch failure | Read the printed CUDA error and confirm that the GPU and driver support the installed Toolkit |
| Transpose verification fails | Indexing, swapped block coordinates, or bounds-check error | Review the input/output row-major indices and check the transposed tile indices |
| Matrix multiplication verification fails | Incorrect row/column indexing or incomplete computation | Check the `k` loop, output indexing, and matrix initialization values |
| Small or inconsistent speedup | Small workload, GPU clock changes, background GPU activity, or noisy timing | Repeat runs with the same dimensions and close other GPU workloads |
| Out of device memory | Matrix dimensions require more memory than available | Reduce the matrix dimensions and rerun the experiment |

---

## 11. Project Structure

```text
PGC-EXPT-6-CUDA_Memory_Optimization_Manual/
│
├── README.md
├── figures/
│   ├── comparison_graph.png
│   └── Padding Comparison.png
├── screenshots/
│   └── screenshots/
│       ├── cuda_version.png
│       ├── gpu_info.png
│       ├── padding_comparison.png
│       ├── run1.png
│       ├── run2.png
│       └── run3.png
└── src/
    └── exp6.cu
```

