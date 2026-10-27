The layout of `tokenizer.bin` is as follows:

### [max_token_length: int32] (27)
It represents the byte count of the longest token in the vocabulary; this value is used during subsequent encoding to pre-allocate buffers or to limit the maximum length of a string after merging.
### Repeated `vocab_size` times:
```diff
+ [score: float32] [n: int32] [n bytes of the token]
```
### All numbers are in little-endian format (<); `i` represents a 4-byte signed integer, and `f` represents a 4-byte floating-point number.