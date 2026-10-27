The forward pass for a single token
```
Token ID → [Lookup Embedding Table] → 288-dimensional vector x
Repeat 6 layers:
      x → RMSNorm → Wq/Wk/Wv → RoPE → Attention (using KV cache) → Wo → Add back x (residual connection)
      x → RMSNorm → W1/W3 → SiLU Gating → W2 → Add back x (residual connection)
→ Final RMSNorm → Multiply by Embedding Table (32,000 × 288) → 32,000 logits → Sample the next token
```
<img width="800" height="455" alt="IMG_8638" src="https://github.com/user-attachments/assets/7c6264d0-a7ed-497a-b93f-42911a2c5cc7" />
<img width="800" height="600" alt="IMG_8639" src="https://github.com/user-attachments/assets/95ffdd72-aeb7-4258-9392-900c4a3d506b" />
