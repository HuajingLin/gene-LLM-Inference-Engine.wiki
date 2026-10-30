## model.safetensors
```diff
- safetensors File Structure
[   8 bytes  ] [   N bytes    ] [   Remaining Part         ]
  Value of N    JSON Header       Raw Tensor Data (Binary)

First 8 bytes: Little-endian uint64, representing the length N of the following JSON header.
JSON Header (N bytes): Contains metadata describing each tensor.
Data Section: Raw binary data for all weights, arranged contiguously.

# Header JSON
{
  "__metadata__": {
    "format": "pt"
  },
  "model.embed_tokens.weight": {
    "dtype": "F16",
    "shape": [32000, 4096],
    "data_offsets": [0, 262144000]
  },
  "model.norm.weight": {
    "dtype": "F32",
    "shape": [4096],
    "data_offsets": [262144000, 262160384]
  }
}
```