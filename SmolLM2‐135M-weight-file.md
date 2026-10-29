## model.safetensors
```diff
- safetensors File Structure
[   8 bytes  ] [   N bytes    ] [   Remaining Part         ]
  Value of N    JSON Header       Raw Tensor Data (Binary)

First 8 bytes: Little-endian uint64, representing the length N of the following JSON header.
JSON Header (N bytes): Contains metadata describing each tensor.
Data Section: Raw binary data for all weights, arranged contiguously.


+ "model.embed_tokens.weight": {
    "dtype": "BF16",
    "shape": [49152, 576],
    "data_offsets": [0, 56623104]
  }

```