```
├───────────────────────────┤
│ dim               4 bytes │ <- Config.dim (int)
├───────────────────────────┤
│ hidden_dim        4 bytes │ <- Config.hidden_dim (int)
├───────────────────────────┤
│ n_layers          4 bytes │ <- Config.n_layers (int)
├───────────────────────────┤
│ n_heads           4 bytes │ <- Config.n_heads (int)
├───────────────────────────┤
│ n_kv_heads        4 bytes │ <- Config.n_kv_heads (int)
├───────────────────────────┤
│ vocab_size        4 bytes │ <- Config.vocab_size (int，A negative value indicates weight sharing.)
├───────────────────────────┤
│ seq_len           4 bytes │ <- Config.seq_len (int)
├───────────────────────────┤
│ token_embedding   ...     │ <- [vocab_size * dim] float32
├───────────────────────────┤
│ rms_att_weight    ...     │ <- [n_layers * dim] float32
├───────────────────────────┤
│ wq                ...     │ <- [n_layers * dim * (n_heads * head_size)] float32
├───────────────────────────┤
│ wk                ...     │ <- [n_layers * dim * (n_kv_heads * head_size)] float32
├───────────────────────────┤
│ wv                ...     │ <- [n_layers * dim * (n_kv_heads * head_size)] float32
├───────────────────────────┤
│ wo                ...     │ <- [n_layers * (n_heads * head_size) * dim] float32
├───────────────────────────┤
│ rms_ffn_weight    ...     │ <- [n_layers * dim] float32
├───────────────────────────┤
│ w1                ...     │ <- [n_layers * dim * hidden_dim] float32
├───────────────────────────┤
│ w2                ...     │ <- [n_layers * hidden_dim * dim] float32
├───────────────────────────┤
│ w3                ...     │ <- [n_layers * dim * hidden_dim] float32
├───────────────────────────┤
│ rms_final_weight  ...     │ <- [dim] float32
├───────────────────────────┤
│ freq_cis_real     ...     │ <- [seq_len * (head_size / 2)] float32 (RoPE Precompute cosine)
├───────────────────────────┤
│ freq_cis_imag     ...     │ <- [seq_len * (head_size / 2)] float32 (RoPE Precompute sine)
├───────────────────────────┤
│ wcls (Optional)  ...      │ <- [vocab_size * dim] float32 (exists only when weights are not shared)
└───────────────────────────┘
```