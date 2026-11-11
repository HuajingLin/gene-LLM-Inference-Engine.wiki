# int8 quantization
```diff
+ $ python tests/verify_kernels.py --exe build/gi_kernel_check
instruction sets supported here: scalar, avx2, avx512
  isa=scalar  offset=0: 365 cases, worst error 1.25e-06
  isa=scalar  offset=1: 365 cases, worst error 1.25e-06
  isa=scalar  offset=3: 365 cases, worst error 1.25e-06
  isa=scalar  offset=5: 365 cases, worst error 1.25e-06
  isa=avx2    offset=0: 365 cases, worst error 2.40e-07
  isa=avx2    offset=1: 365 cases, worst error 2.40e-07
  isa=avx2    offset=3: 365 cases, worst error 2.40e-07
  isa=avx2    offset=5: 365 cases, worst error 2.40e-07
  isa=avx512  offset=0: 365 cases, worst error 5.42e-07
  isa=avx512  offset=1: 365 cases, worst error 5.42e-07
  isa=avx512  offset=3: 365 cases, worst error 5.42e-07
  isa=avx512  offset=5: 365 cases, worst error 5.42e-07
op           cases  worst error   worst case
matvec          27     1.49e-07   2048x1024
matvec_bf16     29     1.56e-07   7x65
matvec_q8       39     1.60e-07   4x16
rmsnorm         26     1.63e-07   n=127
softmax         29     1.79e-07   n=47
silu            25     1.13e-07   n=1
mul             24     3.41e-08   n=47
add             24     5.28e-08   n=17
dot             24     5.42e-07   n=48
axpy            24     5.07e-08   n=63
rope            94     7.62e-08   HF formulation theta=10000 n=128 head=32 pos=3
- PASS  (4380 cases over 3 instruction sets, tolerance 1e-05)

+ $ python tests/verify_quantize.py --build build
quantizer: f32 tied, dims not multiples of 64 done
quantizer: bf16 untied, 8 heads / 2 kv done
quantizer: f16 untied, group tails done
quantizer: bf16 tied, 1 group of 128 done
quantizer: edge cases done
non-finite rejection done
whole model: f32 tied, dims not multiples of 64 done
whole model: bf16 untied, 8 heads / 2 kv done
whole model: f16 untied, group tails done
whole model: bf16 tied, 1 group of 128 done
- PASS

+ $ python tests/verify_threads.py --build build
pool stress done
forward identity: f32_gqa done
forward identity: bf16_odd done
forward identity: bf16_big done
generate identity done
- PASS

+ $ python tests/quant_accuracy.py --build build --model models/SmolLM2-135M --steps 64
reference: native weights   under test: GI_WEIGHTS=int8   model: models/SmolLM2-135M

prompt                              pos   top1    meanKL     maxKL   relRMS p(ref top)  free-run match
Once upon a time, there was a li     65  93.8%  9.35e-03  4.81e-01 2.77e-02      0.567            4/52
The capital of France is             65 100.0%  8.79e-03  4.92e-01 5.05e-02      0.708           60/60
def fibonacci(n):     """Return      65  95.4%  1.52e-02  9.03e-01 2.39e-02      0.696           19/47
In 1969, Neil Armstrong became t     65 100.0%  1.34e-02  7.81e-01 3.01e-02      0.558           51/51
Photosynthesis is the process by     65  96.9%  9.03e-03  4.96e-01 2.05e-02      0.448            1/57
Q: What is 17 + 25? A:               65  95.4%  1.12e-02  6.68e-01 2.08e-02      0.628           27/50
Dear Sir or Madam,  I am writing     65 100.0%  1.87e-02  6.21e-01 5.95e-02      0.354           53/53
The three laws of thermodynamics     65 100.0%  9.05e-03  4.92e-01 4.76e-02      0.582           58/58
Je m'appelle Marie et j'habite       65  96.9%  1.01e-02  5.50e-01 2.41e-02      0.622           54/54
SELECT name, age FROM users WHER     65  96.9%  1.26e-02  7.02e-01 3.83e-02      0.653            9/58

summary over 10 prompts: top-1 agreement 97.5% (min 93.8%), mean KL 1.17e-02, worst KL 9.03e-01, relative RMS logit error 3.43e-02, free-running greedy output identical up to the first difference at 336 of 540 generated tokens

+ $ for t in 1 2 3 4; do ./build/gi_bench --model models/SmolLM2-135M --max-seq-len 2048 --weights int8 --threads t--labelqt | grep -E "threads|decode latency|weights read"; done
  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 1
  decode latency per token  median 14.730 ms | p95 22.806 ms | min 12.696 ms | max 39.768 ms
  weights read per token       132.4 MiB  ->  9.42 GB/s, 18.26 GFLOP/s (at median latency)
  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 2
  decode latency per token  median 9.715 ms | p95 12.076 ms | min 8.384 ms | max 14.012 ms
  weights read per token       132.4 MiB  ->  14.29 GB/s, 27.69 GFLOP/s (at median latency)
  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 3
  decode latency per token  median 9.362 ms | p95 10.975 ms | min 7.680 ms | max 15.165 ms
  weights read per token       132.4 MiB  ->  14.83 GB/s, 28.74 GFLOP/s (at median latency)
  dim 576, layers 30, heads 9/3, vocab 49152, context 2048 | gcc 15.2.0 | NDEBUG (optimized build) | kernels: avx512 | threads: 4
  decode latency per token  median 9.514 ms | p95 11.033 ms | min 7.878 ms | max 15.014 ms
  weights read per token       132.4 MiB  ->  14.59 GB/s, 28.28 GFLOP/s (at median latency)
```