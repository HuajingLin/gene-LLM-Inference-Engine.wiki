The layout of `tokenizer.bin` is as follows:

### [max_token_length: int32] (27)
It represents the byte count of the longest token in the vocabulary; this value is used during subsequent encoding to pre-allocate buffers or to limit the maximum length of a string after merging.
### Repeated `vocab_size` (32,000) times:
```diff
+ [score: float32] [n: int32] [n bytes of the token]
```
### All numbers are in little-endian format (<); `i` represents a 4-byte signed integer, and `f` represents a 4-byte floating-point number.

### Three core containers:
```diff
+ std::vector<std::string> vocab_;              maps ID —> piece string (array, for forward lookup)
+ std::vector<float> scores_;                   maps ID —> merge score (BPE merge priority)
+ std::unordered_map<std::string, int> lookup_; maps piece —> ID (hash map, for reverse lookup)
```
```diff
# encode
tokens = [BOS] + tokens encoded from the text + ([EOS] optional)

# Special IDs in the Llama 2 Vocabulary

ID	Token	Meaning
0	<unk>	Unknown token
1	<s>	BOS (Beginning of Sequence)
2	</s>	EOS (End of Sequence)
```