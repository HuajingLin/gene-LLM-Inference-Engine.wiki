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
│ vocab_size        4 bytes │ <- Config.vocab_size (int，若为负数代表权重共享)
├───────────────────────────┤
│ seq_len           4 bytes │ <- Config.seq_len (int)
├───────────────────────────┤
│ token_embedding   ...     │ <- [vocab_size * dim] 个 float32
├───────────────────────────┤
│ rms_att_weight    ...     │ <- [n_layers * dim] 个 float32
├───────────────────────────┤
│ wq                ...     │ <- [n_layers * dim * (n_heads * head_size)] 个 float32
├───────────────────────────┤
│ wk                ...     │ <- [n_layers * dim * (n_kv_heads * head_size)] 个 float32
├───────────────────────────┤
│ wv                ...     │ <- [n_layers * dim * (n_kv_heads * head_size)] 个 float32
├───────────────────────────┤
│ wo                ...     │ <- [n_layers * (n_heads * head_size) * dim] 个 float32
├───────────────────────────┤
│ rms_ffn_weight    ...     │ <- [n_layers * dim] 个 float32
├───────────────────────────┤
│ w1                ...     │ <- [n_layers * dim * hidden_dim] 个 float32
├───────────────────────────┤
│ w2                ...     │ <- [n_layers * hidden_dim * dim] 个 float32
├───────────────────────────┤
│ w3                ...     │ <- [n_layers * dim * hidden_dim] 个 float32
├───────────────────────────┤
│ rms_final_weight  ...     │ <- [dim] 个 float32
├───────────────────────────┤
│ freq_cis_real     ...     │ <- [seq_len * (head_size / 2)] 个 float32 (RoPE 预计算余弦)
├───────────────────────────┤
│ freq_cis_imag     ...     │ <- [seq_len * (head_size / 2)] 个 float32 (RoPE 预计算正弦)
├───────────────────────────┤
│ wcls (可选)       ...     │ <- [vocab_size * dim] 个 float32 (仅当未共享权重时存在)
└───────────────────────────┘
```