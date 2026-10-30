```diff
# SmolLM2-135M Model Parameters
config  dim             	576				Model hidden dimension
config  hidden_dim			1536			FFN intermediate layer dimension
config  n_layers        	30				Number of Transformer layers
config  n_heads				9				Number of query attention heads
config  n_kv_heads      	3				Number of key/value heads
config  vocab_size      	49152			Vocabulary size
config  seq_len				8192			Maximum context length
config  shared_classifier	1
config  head_size       	64
config  kv_dim				192				Total key/value dimension
config  file_size       	269060552
config  attn_dim        	576				Total attention dimension
config  head_dim        	64				Dimension per attention head
config  rope_theta      	100000			RoPE positional encoding parameter
config  rms_norm_eps    	9.99999975e-06	Numerical stability parameter for RMSNorm
config  rope_style      	half_split
tensor  model.embed_tokens.weight       30536
...
```