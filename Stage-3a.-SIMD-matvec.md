# How to Implement Performance Optimization
* create a KernelTable in KernelTable.h file.
* create a State save current table in kernel.cpp file.
* Invoke the appropriate kernel based on the current state.
* SIMD: kernels_avx2.cpp and kernels_avx512.cpp

# output:
```diff
# 1. Operator-level correctness testing
$ python tests/verify_kernels.py --exe build/gi_kernel_check 

instruction sets supported here: scalar, avx2, avx512
  isa=scalar  offset=0: 297 cases, worst error 1.34e-06
  isa=scalar  offset=1: 297 cases, worst error 1.34e-06
  isa=scalar  offset=3: 297 cases, worst error 1.34e-06
  isa=scalar  offset=5: 297 cases, worst error 1.34e-06
  isa=avx2    offset=0: 297 cases, worst error 1.34e-06
  isa=avx2    offset=1: 297 cases, worst error 1.34e-06
  isa=avx2    offset=3: 297 cases, worst error 1.34e-06
  isa=avx2    offset=5: 297 cases, worst error 1.34e-06
  isa=avx512  offset=0: 297 cases, worst error 1.34e-06
  isa=avx512  offset=1: 297 cases, worst error 1.34e-06
  isa=avx512  offset=3: 297 cases, worst error 1.34e-06
  isa=avx512  offset=5: 297 cases, worst error 1.34e-06
op       cases  worst error   worst case
matvec      27     1.49e-07   2048x1024
rmsnorm     26     2.32e-07   n=7
softmax     29     1.34e-06   n=32000
silu        25     9.63e-08   n=64
mul         24     5.65e-08   n=129
add         24     5.58e-08   n=576
dot         24     1.24e-06   n=129
axpy        24     4.60e-08   n=768
rope        94     9.50e-08   HF formulation theta=100000 n=128 head=32 pos=3
- PASS  (3564 cases over 3 instruction sets, tolerance 1e-05)

# 2. Operator-level performance testing 
$ ./build/gi_kernel_bench

isa      shape               MiB    GFLOP/s         GB/s    us/call
scalar   576x576            1.27       2.45         4.90      270.7
avx2     576x576            1.27      42.10        84.20       15.8
avx512   576x576            1.27      42.65        85.29       15.6
scalar   1536x576           3.38       2.45         4.90      722.0
avx2     1536x576           3.38      29.23        58.46       60.5
avx512   1536x576           3.38      29.39        58.79       60.2
scalar   576x1536           3.38       2.28         4.57      774.7
avx2     576x1536           3.38      29.75        59.50       59.5
avx512   576x1536           3.38      29.04        58.09       60.9
scalar   49152x576        108.00       2.29         4.57    24777.1
avx2     49152x576        108.00       7.77        15.53     7291.6
avx512   49152x576        108.00       7.62        15.24     7431.4

# 3. End-to-end performance testing (one run for each of the three instruction sets) model Transformer, Sampler
$ for isa in scalar avx2 avx512; do ./build/gi_bench --model models/SmolLM2-135M --isa $isa --label $isa; done

- model: models/SmolLM2-135M   label: scalar
  dim 576, layers 30, heads 9/3, vocab 49152, context 8192 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: scalar
workload: 32 prompt + 128 decode positions, 5 measured runs (+1 warmup)

speed
  prefill                        9.9 tokens/s   (median of runs)
  decode                         7.6 tokens/s   (mean over all runs)
  decode latency per token  median 127.287 ms | p95 149.969 ms | min 122.090 ms | max 207.929 ms
  weights read per token       513.1 MiB  ->  4.23 GB/s, 2.11 GFLOP/s (at median latency)
memory
  weights file (mmap)          256.6 MiB
  KV cache                     360.0 MiB
  scratch buffers                0.5 MiB
  resident, before / after loading the checkpoint   3.9 / 774.4 MiB
  peak resident (whole run)                         1052.5 MiB

| label  | prefill tok/s | decode tok/s | median ms/token | GFLOP/s | peak RSS MiB |
|--------|---------------|--------------|-----------------|---------|--------------|
| scalar | 9.9           | 7.6          | 127.287         | 2.11    | 1052.5       |

- model: models/SmolLM2-135M   label: avx2
  dim 576, layers 30, heads 9/3, vocab 49152, context 8192 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx2
workload: 32 prompt + 128 decode positions, 5 measured runs (+1 warmup)

speed
  prefill                       30.7 tokens/s   (median of runs)
  decode                        23.4 tokens/s   (mean over all runs)
  decode latency per token  median 42.341 ms | p95 47.495 ms | min 38.474 ms | max 81.124 ms
  weights read per token       513.1 MiB  ->  12.71 GB/s, 6.35 GFLOP/s (at median latency)
memory
  weights file (mmap)          256.6 MiB
  KV cache                     360.0 MiB
  scratch buffers                0.5 MiB
  resident, before / after loading the checkpoint   3.9 / 775.3 MiB
  peak resident (whole run)                         1136.3 MiB

| label | prefill tok/s | decode tok/s | median ms/token | GFLOP/s | peak RSS MiB |
|-------|---------------|--------------|-----------------|---------|--------------|
| avx2  | 30.7          | 23.4         | 42.341          | 6.35    | 1136.3       |

- model: models/SmolLM2-135M   label: avx512
  dim 576, layers 30, heads 9/3, vocab 49152, context 8192 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512
workload: 32 prompt + 128 decode positions, 5 measured runs (+1 warmup)

speed
  prefill                       29.8 tokens/s   (median of runs)
  decode                        23.0 tokens/s   (mean over all runs)
  decode latency per token  median 43.038 ms | p95 47.390 ms | min 39.426 ms | max 65.393 ms
  weights read per token       513.1 MiB  ->  12.50 GB/s, 6.25 GFLOP/s (at median latency)
memory
  weights file (mmap)          256.6 MiB
  KV cache                     360.0 MiB
  scratch buffers                0.5 MiB
  resident, before / after loading the checkpoint   3.9 / 775.3 MiB
  peak resident (whole run)                         1136.6 MiB

| label  | prefill tok/s | decode tok/s | median ms/token | GFLOP/s | peak RSS MiB |
|--------|---------------|--------------|-----------------|---------|--------------|
| avx512 | 29.8          | 23.0         | 43.038          | 6.25    | 1136.6       |

# 4. End-to-End Correctness Testing (Aligned with HuggingFace)
$ for isa in scalar avx2 avx512; do GI_ISA=$isa python tests/verify_generate_hf.py --exe build/gi_generate --model-dir models/SmolLM2-135M --hf-golden golden_hf; done

prompt: 4 tokens identical; greedy: 24 of 24 generated tokens identical to transformers
Once upon a time, there was a little girl named Lily. She lived in a big house with her family, but she didn't have
- PASS

prompt: 4 tokens identical; greedy: 24 of 24 generated tokens identical to transformers
Once upon a time, there was a little girl named Lily. She lived in a big house with her family, but she didn't have
- PASS

prompt: 4 tokens identical; greedy: 24 of 24 generated tokens identical to transformers
Once upon a time, there was a little girl named Lily. She lived in a big house with her family, but she didn't have
- PASS
```

# Results
```diff
                        scalar		avx2		avx512
decode                  7.6 tok/s	23.4 tok/s	23.0 tok/s
prefil                  9.9 tok/s	30.7 tok/s	29.8 tok/s
effective bandwidth     4.2 GB/s	12.7 GB/s	12.5 GB/s

```
## How many bytes must be read for each token?
* During decoding, generating a single token requires reading the model's entire set of weights from memory (including the Q/K/V/O projections for each layer, the gate/up/down projections in the MLP blocks, the final `lm_head`, etc.), in addition to reading the current KV cache. Therefore:   
bytes_per_token ≈ number of parameters × bytes per parameter + KV cache read volume.   
* the weights are fp32 (4 bytes): approximately 540 MB/token   
* effective bandwidth = Bytes per token × decoding speed (tokens/s)   
12.7 GB/s ≈  0.54 GB/tokens × 23.4 tokens/s    

## What do these three figures of effective bandwidth tell us?
* Scalar 4.2 GB/s: The bottleneck is computation. The scalar code runs too slowly to fully saturate the memory bandwidth.
* AVX2 12.7 GB/s: SIMD accelerates computation by approximately 3x, bringing performance closer to the limit of the memory bandwidth.
* AVX-512 12.5 GB/s: Roughly the same as AVX2. This indicates that the process has become memory-bound; further increasing computational speed yields no benefit, as time is primarily spent waiting for data to be fetched from memory.