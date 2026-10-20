* Each token is typically represented by 288 numbers within the model.   
每个 Token 在模型内部通常用 288 个数字来表示 &emsp;&emsp; 每个 Token → 288 维向量    
288 是 stories15M 这类小型模型采用的设计参数之一   

* 288 × 288 矩阵的作用，是把一个 288 维向量映射成另一个 288 维向量。
```diff
|    简单示例  |    stories15M    |
|-------------|----:|
| 向量长度     | 3   | 288        |
| 权重矩阵     | 3×3 | 288 × 288  |
| 输入数字个数 | 3   | 288        |
| 输出数字个数 | 3   | 288        |
```
* Fields in stories15M.bin
(1) 文件头中的7个整数。
```
    字段   |   值   | 通俗解释
---------- | ----- | -------------------------
dim        | 288   | 每个 Token 的内部向量长度
hidden_dim | 768   | 前馈网络中间层的宽度
n_layers   | 6     | Transformer 模块重复 6 次
n_heads    | 6     | 每层注意力机制有 6 个头
n_kv_heads | 6     | Key 和 Value 使用 6 个头
vocab_size | 32000 | 词表包含 32,000 个 Token ID
seq_len    | 256   | 训练配置支持的最大序列长度
```

