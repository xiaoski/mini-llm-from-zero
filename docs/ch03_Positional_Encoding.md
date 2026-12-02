# 位置编码（Positional Encoding）：给 Transformer 注入语序

> 本章承接第 2 章产出的词嵌入张量 `(B, L, D)`，解决词嵌入与后续 Self-Attention 本身对语序不敏感的问题，对比两种经典绝对位置编码方案，并为第 4 章的 Self-Attention 与第 6 章的 RoPE 升级铺路。

## 1. 只有词嵌入还不够：缺失的语序信息

* **痛点演示**：对比 `"老虎追猎物"` 与 `"猎物追老虎"` 的词嵌入结果——向量集合完全一致，仅排列顺序不同。
* **引出需求**：后续 Self-Attention 本身对输入顺序不敏感（置换等变），必须在模型中显式注入位置信息。

## 2. 方案一：可学习绝对位置编码（Learned Positional Embedding）

* **思路**：为每个位置 `0, 1, ..., L-1` 分配可学习向量 `nn.Embedding(max_seq_len, d_model)`，直接与 Token Embedding 相加：`x = token_emb(ids) + pos_emb(positions)`。
* **代码演示**（`steps/ch03_positional_encoding/learned_pos.py`）：
  * 最小可运行实现与 `(B, L, D)` 输出校验；
  * 演示输入长度超过 `max_seq_len` 时的越界问题。
* **局限总结**：最大长度写死、无法外推，且长尾位置训练不充分。

## 3. 方案二：正弦/余弦位置编码（Sinusoidal Positional Encoding）

* **直觉类比**：不同频率的 $\sin/\cos$ 波形类似时钟的秒针、分针与时针，为每个位置生成唯一坐标；由和角公式引出“相对偏移可表示为线性旋转”的性质。
* **代码实现与实测**（`steps/ch03_positional_encoding/sinusoidal_pos.py`）：
  * 使用 `register_buffer` 手写无参数的正弦/余弦位置编码；
  * 实测不同位置向量两两之间的点积/余弦相似度矩阵，验证“距离越近相似度越高，且仅与相对距离 $|i - j|$ 相关”。

## 4. 方案对比与本章交付组件

* **横向对比表**：对比 `Learned Positional Embedding` 与 `Sinusoidal Positional Encoding`（参数量、长度外推、相对位置表达、实现复杂度）。
* **埋下第 6 章升级伏笔**：
  * 两者均属于输入层相加的**绝对位置编码**，深层传播易稀释、长上下文外推衰减明显；
  * 第 3~5 章先用极简版本搭通最小可运行模型（MVP），第 6 章再升级为对齐 MiniMind-3 的 **RoPE（旋转位置编码）**，把位置注入从输入层彻底解耦到每层 Attention 的 Q/K 上。
* **组装输入层统一入口**（`steps/ch03_positional_encoding/input_embedding.py`）：
  * 串联 `model/bpe_6400.json` $\to$ Batch Padding `(B, L)` $\to$ `TokenEmbedding + PosEncoding` $\to$ `(B, L, D)`，直接对接第 4 章的 Self-Attention。
