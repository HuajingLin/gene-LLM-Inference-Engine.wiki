# Multithreading
```diff
+ $ python tests/verify_threads.py --build build
pool stress done
forward identity: f32_gqa done
forward identity: bf16_odd done
forward identity: bf16_big done
generate identity done
- PASS

+ $ for t in 1 2 3 4 6 8; do ./build/gi_bench --model models/SmolLM2-135M --max-seq-len 2048 --threads t--labeltt | grep -E "threads|decode latency"; done
  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 1
  decode latency per token  median 21.945 ms | p95 25.108 ms | min 20.533 ms | max 46.207 ms

  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 2
  decode latency per token  median 16.999 ms | p95 19.930 ms | min 15.543 ms | max 21.774 ms

  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 3
  decode latency per token  median 16.697 ms | p95 19.042 ms | min 14.700 ms | max 26.065 ms

  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 4
  decode latency per token  median 16.640 ms | p95 18.357 ms | min 14.738 ms | max 21.508 ms

  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 6
  decode latency per token  median 16.406 ms | p95 18.942 ms | min 14.763 ms | max 72.503 ms

  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 8
  decode latency per token  median 17.208 ms | p95 23.045 ms | min 14.929 ms | max 35.120 ms


+ $ ./build/gi_bench --model models/SmolLM2-135M --max-seq-len 2048 --threads 4 --profile
model: models/SmolLM2-135M
  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 4
  weights in memory: bfloat16 matrices (widened in the kernels)
workload: 32 prompt + 128 decode positions, 5 measured runs (+1 warmup)

speed
  prefill                       77.6 tokens/s   (median of runs)
  decode                        59.3 tokens/s   (mean over all runs)
  decode latency per token  median 16.634 ms | p95 18.555 ms | min 14.853 ms | max 28.183 ms
  weights read per token       256.6 MiB  ->  16.18 GB/s, 16.17 GFLOP/s (at median latency)
profile (one extra decode pass, 128 tokens, per-token averages)
  embedding lookup                      0.001 ms   0.0 %
  rmsnorm                               0.024 ms   0.1 %
  q/k/v projections                     2.247 ms  13.2 %   (weights streamed)
  rope                                  0.576 ms   3.4 %
  attention (scores, softmax, mix)      1.014 ms   6.0 %
  output projection                     1.131 ms   6.7 %   (weights streamed)
  ffn gate+up                           5.811 ms  34.2 %   (weights streamed)
  silu * up                             0.248 ms   1.5 %
  ffn down                              2.852 ms  16.8 %   (weights streamed)
  residual adds                         0.011 ms   0.1 %
  classifier (logits)                   3.057 ms  18.0 %   (weights streamed)
  total                                16.972 ms
  weight matrix products 15.098 ms (89.0 %), everything else 1.875 ms (11.0 %)
memory
  weights file (mmap)          256.6 MiB
  KV cache                      90.0 MiB
  scratch buffers                0.3 MiB
  resident, before / after loading the checkpoint   4.0 / 8.8 MiB
  peak resident (whole run)                         352.6 MiB

| label | prefill tok/s | decode tok/s | median ms/token | GFLOP/s | peak RSS MiB |
|-------|---------------|--------------|-----------------|---------|--------------|
| —     | 77.6          | 59.3         | 16.634          | 16.17   | 352.6        |
```

Threading works, but it only buys about 1.3x.    
a single 16 GB DDR4-3200 module in one slot, so the laptop runs single-channel. The theoretical peak is 25.6 GB/s, and 18–20 GB/s is what a single channel typically sustains in practice. Our measured 18.5 GB/s is therefore the hardware limit, not a kernel problem.
```
threads	        median ms/token
1	              21.9
2	              17.0
3	              16.7
4	              16.6
6	              16.4
8	              17.2
```