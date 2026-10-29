```diff
+ apply_rope(v: np.ndarray, pos: int, head_size: int) -> np.ndarray:

1. Input vector v
v.shape == (288,)
head_size == 48
pos == 5
The 288 numbers in the vector can be divided into 6 heads.

2. Generate frequencies (`freqs`), with one frequency corresponding to each 2D dimension pair.
+ freqs = np.tile(rope_freqs(head_size), v.shape[0] // head_size)
The expression `v.shape[0] // head_size` indicates that there are 288 / 48 = 6 heads in total.

`rope_freqs(48)` returns 24 frequencies.
+ return 1.0 / (10000.0 ** (np.arange(0, head_size, 2, dtype=np.float64) / head_size))

Step 1: Generate dimension indices: 
+ np.arange(0, 48, 2, dtype=np.float64)

[ 0.,  2.,  4.,  6.,  8., 10.,
12., 14., 16., 18., 20., 22.,
24., 26., 28., 30., 32., 34.,
36., 38., 40., 42., 44., 46.]

Step 2: Divide each index by `head_size` (48):
`i / 48`, where `i = 0, 2, 4, ..., 46`

Step 3: Calculate each frequency:
```
<img width="139" height="60" alt="20" src="https://github.com/user-attachments/assets/23019edb-8210-4f4e-b602-e4235c201a94" />    

```diff
np.tile([1.0, 0.1, 0.01, 0.001 …], 6)
freqs = 1.0, 0.1, 0.01, 0.001 …1.0, 0.1, 0.01, 0.001 …1.0, 0.1, 0.01, 0.001 … (288)

Head 0 consists of 24 pairs—(v₀, v₁), (v₂, v₃), etc.—with each pair sharing a single frequency.
- Every Head utilizes the same set of frequencies.

3. Calculating the rotation angle
+ angle = pos × freqs
```
<img width="115" height="44" alt="19" src="https://github.com/user-attachments/assets/09c0d94f-daa9-4906-875f-9c81e42e08c1" />

```diff
Where:
 - m corresponds to `pos` in the code.
 - Wi corresponds to a frequency in `freqs`.
 - ⊖m,i corresponds to a rotation angle in `angle`.

Example:
pos = 5
freqs = [1.0, 0.01, ... 1.0, 0.01]

angle = [5.0, 0.05, ... 5.0, 0.05]

- This means that for a given token position, different dimension pairs can have different rotation angles. 
- Two heads, however, use the same sequence of frequencies.

4. Calculate sine and cosine
+ cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)

Continuing with the previous example:
angle = [5.0, 0.05, 5.0, 0.05]

Then:
cos = [cos(5), cos(0.05), cos(5), cos(0.05)]
sin = [sin(5), sin(0.05), sin(5), sin(0.05)]

The approximate numerical values ​​are:
cos = [0.28366, 0.99875, 0.28366, 0.99875]
sin = [-0.95892, 0.04998, -0.95892, 0.04998]

.astype(np.float32) converts the results to float32

5. Reshaping a 1D vector into 2D pairs
+ pairs = v.reshape(-1, 2)
This is the key to understanding the rotation formulas in the following two lines.

Suppose the input is:                  Original shape: v.shape == (8,)
v = np.array([
1, 2, 3, 4,
5, 6, 7, 8
], dtype=np.float32)

After executing:
+ pairs = v.reshape(-1, 2)

The result is:    pairs.shape == (4, 2)
pairs = [
[1, 2],
[3, 4],
[5, 6],
[7, 8]
]
- Why (-1, 2)?
- 2: Each row contains two adjacent dimensions.
- -1: Allows NumPy to automatically calculate the required number of rows.

6. Create an output array
+ out = np.empty_like(pairs)
This line creates an array with the same shape and data type as `pairs`.


7. The two most critical lines: performing the actual 2D rotation
+ out[:, 0] = pairs[:, 0] * cos - pairs[:, 1] * sin
+ out[:, 1] = pairs[:, 0] * sin + pairs[:, 1] * cos

These two lines of code implement a standard 2D rotation matrix.

This corresponds exactly to the following equations:
x' = x cosθ - y sinθ
y' = x sinθ + y cosθ

`pairs[:, 0]` extracts the 0th column from all rows.

- For `pairs[:, 0] * cos`, NumPy performs an element-wise operation across the entire array.

8. Restoring the original 1D vector
+ return out.reshape(-1)  (288, )
```