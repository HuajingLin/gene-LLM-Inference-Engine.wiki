The forward pass for a single token
```diff
+ Token ID → [Lookup Embedding Table] → x float[288]
- Repeat 6 layers:
      x → RMSNorm → Wq/Wk/Wv → RoPE → Attention (using KV cache) → Wo → Add back x (residual connection)
      x → RMSNorm → W1/W3 → SiLU Gating → W2 → Add back x (residual connection)
→ Final RMSNorm → Multiply by Embedding Table (32,000 × 288) → 32,000 logits → Sample the next token
```
<img width="800" height="455" alt="IMG_8638" src="https://github.com/user-attachments/assets/7c6264d0-a7ed-497a-b93f-42911a2c5cc7" />
<img width="800" height="600" alt="IMG_8639" src="https://github.com/user-attachments/assets/95ffdd72-aeb7-4258-9392-900c4a3d506b" />

```diff
# data flow
                  w["token_embedding"]                  w["rms_att"][288]                   w["wq"][288 × 288]
Token ID (int32) ---------------------→ x float[288] ---------------------→ xb float[288] ---------------------→ q float[288]
                                                                                            w["wk"][288 × 288]
                                                                                          ---------------------→ k float[288] --------> key_cache
                                                                                            v["wv"][288 × 288]
                                                                                          ---------------------→ v float[288] --------> value_cache
# heads loop (for example: 5 tokens)
scores float[5]    = K float[5][48] @ qh float[48]
attn_out float[48] = V float[5][48] @ scores float[5]
# End loop

x float[288] = x + w["wo"][288 × 288] @ attn_out float[288]

               w["rms_ffn"][288]                   w["w1"][768 × 288]
x float[288] ---------------------→ xb float[288] ---------------------→ gate float[768]
                                                   w["w3"][768 × 288]
                                                  ---------------------→ up float[768]

x float[288] = x + w["w2"][288 × 768] @ (gate * up) float[768]

               w["rms_final"][288]                 w["wcls"][32000 × 288] 
x float[288] ---------------------→ x float[288] -----------------------→ logits float[32000]

```