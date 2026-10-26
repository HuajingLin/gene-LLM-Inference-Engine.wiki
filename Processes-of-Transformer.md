The forward pass for a single token
```
Token ID → [Lookup Embedding Table] → 288-dimensional vector x
Repeat 6 layers:
      x → RMSNorm → Wq/Wk/Wv → RoPE → Attention (using KV cache) → Wo → Add back x (residual connection)
      x → RMSNorm → W1/W3 → SiLU Gating → W2 → Add back x (residual connection)
→ Final RMSNorm → Multiply by Embedding Table (32,000 × 288) → 32,000 logits → Sample the next token
```