Process of Attention calculation for each layer
## 1. Create the attention output vector
```diff
+ attn_out = np.empty(c.dim, dtype=np.float32)
```
Create a NumPy array of length c.dim (288) to store the computation results from all attention heads.
```diff
c.dim = 288
c.n_heads = 6
hs = 48

attn_out.shape  # = (288,)
```
## 2. Iterate through all query heads
```diff
+ for h in range(c.n_heads):   # (h = 0, 1, 2, … 5)
```
## 3. Determine which KV head to use for the current query head
```diff
+ kvh = h // c.kv_mul     ( kv_mul = n_heads // n_kv_heads = 6 / 6 = 1 )
```
This is the key to GQA (Grouped-Query Attention).
- h: The index of the query head.
- kvh: The index of the corresponding key/value head.
- c.kv_mul: The number of query heads that share a single KV head.

## 4. Extract the current Query head
```diff
+ qh = q[h * hs:(h + 1) * hs]   Each qh is a 1D vector of length 48: qh.shape  # (48,)
```
## 5. Retrieve historical Keys and Values ​​from the KV Cache
```diff
+ K = self.key_cache[ l, :pos + 1, kvh * hs:(kvh + 1) * hs]
+ V = self.value_cache[ l, :pos + 1, kvh * hs:(kvh + 1) * hs]

These two lines retrieve 
- all historical Keys and Values ​​up to the current position
for the given layer and KV head.

# Assuming: pos = 5, kvh = 1
K = self.key_cache[ l, 0:6, 48:96 ]
V = self.value_cache[ l, 0:6, 48:96 ]

The corresponding shapes are:
K.shape  # (6, 48)
V.shape  # (6, 48)
```
This means there are 6 tokens, with each token represented by a 1D vector of length 48.

## 6. Calculate attention scores
```diff
+ scores = (K @ qh) / np.sqrt(np.float32(hs))

Given:
K.shape   # (6, 48)
qh.shape  # (48,)

After matrix multiplication, the shape of scores (K @ qh) is (6,). 
- This yields 6 scores, each representing the degree of match between the current Query and one of the 6 historical Keys.
Dividing by hs scales the dot-product scores, preventing the values ​​from becoming too large.

```
## 7. Calculate the weighted Value and write it to the position corresponding to the current head
```diff
+ attn_out[h * hs:(h + 1) * hs] = softmax(scores) @ V
```
Total output vector: attn_out[ h * hs : (h + 1) * hs ]   
Within the total output vector, select the `hs` positions corresponding to the current head.   
   
softmax(scores) @ V   
Shape: (6, ) @ (6, 48) -> (48, )   

First, $\color{red}{\text{convert the 6 scores into attention weights that sum to 1}}$, then compute a weighted sum of the 6 historical Value vectors to obtain a 1D vector of length 48.   

Therefore, this line can be understood as:   
Calculating the attention result for the current head and placing that result into the corresponding slice of `attn_out`.   
   
Once the loop finishes, the results from all heads have been written into `attn_out`.   
   
## 8. Output projection and residual connection
```diff
+ x = x + w["wo"][l] @ attn_out
```
First, calculate: w["wo"][l] @ attn_out
`w["wo"][l]` is the output projection matrix for the current layer, typically with a shape of (c.dim, c.dim) — e.g., (288, 288).   
Since `attn_out` has a shape of (c.dim, ), the resulting output is also a vector of dimension `c.dim`.   
   
The purpose of the output projection is to apply a linear transformation to the concatenated results from all attention heads, allowing information from different heads to be combined.   
   
Next: x = x + …   
   
Adding the attention output back to the original `x` constitutes a residual connection.   
Mathematically:   
x_new = x_old + W_O * attn_out   
Here, `x` is not simply replaced by the attention result; instead, the original information is preserved, with the information extracted by the attention module layered on top. This facilitates information flow and the training of deep networks.   
   
## Finally, keep in mind the roles within this module:
- Q (Query): Determines what the current token should look for within the historical information.
- K (Key): Matches with the Query to calculate an attention score for each historical token. - V (Value): Provides the actual historical information to be aggregated.
- Multi-head mechanism: Extracts information in parallel from different representation subspaces.
- Output projection ($W_O$): Integrates the results from the various heads.
- Residual connection: Adds the information extracted via attention back to the original input.

