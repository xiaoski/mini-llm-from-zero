# 扩展阅读：Word2Vec 原理与训练代码全拆解

> 本文是第 2 章 [Token Embedding：从离散符号到语义空间](./ch02_Embedding.md) 的配套扩展阅读。主线章节聚焦于现代 LLM 的词嵌入机制，而本文专门把经典 **Word2Vec** 的两种训练架构、为什么代码里会有 `in_emb` / `out_emb` 两张表、负采样（SGNS）损失推导，以及仓库脚本 [train_embedding_demo.py](../steps/ch02_embedding/train_embedding_demo.py) 的工程实现从头拆解清楚。

---

## 1. Word2Vec 的两种核心训练方式：CBOW vs Skip-gram

Word2Vec（Mikolov et al., 2013）的核心思想源自**分布式假说**：不需要任何人工语义标注，只需在海量无标注文本上构造一个**“局部上下文预测”**的自监督任务，把词向量作为网络的可学习权重顺带训出来。

围绕“中心词（Center Word）”和“左右滑动窗口内的上下文词（Context Words）”，Word2Vec 设计了两种对称的训练架构：

![Word2Vec 两种核心训练架构：CBOW vs Skip-gram](./images/ch02_ext_cbow_vs_skipgram.svg)

以句子 `"一只 可爱的 [猫] 趴在 沙发上"`、窗口半径 `window = 2` 为例：

### 1.1 CBOW（Continuous Bag-of-Words，连续词袋）
* **任务**：遮住中间词 `[猫]`，拿周围 4 个上下文词（`一只`、`可爱的`、`趴在`、`沙发上`）去预测中心词 `[猫]`。
* **前向计算**：
  1. 用输入权重矩阵 $W_{\text{in}}$ 查出 4 个上下文词的向量，直接**求平均**得到一个 $D$ 维隐藏向量 $h = \frac{1}{4}\sum u_{\text{ctx}}$；
  2. 用输出权重矩阵 $W_{\text{out}}$ 把 $h$ 映射回词表大小 $V$，做 Softmax 预测中心词的概率分布。
* **为什么叫“词袋（Bag-of-Words）”**：把周围词向量直接求和/平均后，它们的先后顺序就被完全抹平了。

### 1.2 Skip-gram（跳字模型，本项目采用）
* **任务**：反过来，给定中心词 `[猫]`，让模型分别预测它左右窗口里的每一个上下文词，拆成 4 条独立的训练样本对：
  * `("猫", "一只")`、`("猫", "可爱的")`、`("猫", "趴在")`、`("猫", "沙发上")`
* **前向计算**：
  1. 用输入权重矩阵 $W_{\text{in}}$ 直接按中心词 ID 取出一行，得到隐藏向量 $u = W_{\text{in}}[c]$；
  2. 用输出权重矩阵 $W_{\text{out}}$ 把 $u$ 映射回词表大小 $V$，分别对每个真实上下文词计算预测损失。

### 1.3 CBOW 与 Skip-gram 横向对比

| 对比维度 | CBOW | Skip-gram |
| :--- | :--- | :--- |
| **输入 $\to$ 输出** | 多个上下文词 $\to$ 1 个中心词 | 1 个中心词 $\to$ 多个上下文词 |
| **单个窗口构造样本数** | 1 条（所有上下文词平均成 1 个向量） | $2 \times \text{window}$ 条（每个邻居单独成对） |
| **训练速度** | 更快（梯度更新次数少） | 相对慢一些（但配合负采样依然很快） |
| **对低频词的表现** | 较弱（上下文平均会稀释低频词梯度） | **更强**（每个低频词作为中心词都能获得多次独立梯度更新） |
| **适用场景** | 超大规模语料、偏重高频词与训练速度 | 中小规模语料、希望低频词语义更扎实（**本项目选型**） |

---

## 2. 为什么代码里会有 `in_emb` 和 `out_emb` 两张表？

第一次读 Word2Vec 代码的同学，几乎都会冒出一个疑问：**我明明只想训一张词向量表，为什么代码里凭空冒出 `in_emb` 和 `out_emb` 两张 `(V, D)` 查表矩阵？**

把网络结构摊开看，答案其实非常朴素。

### 2.1 来源：Word2Vec 本身就是一个“两层”线性网络

不管是 CBOW 还是 Skip-gram，本质上都是一个**没有隐藏激活函数的两层神经网络**：

```text
中心词 One-Hot (V,)  ──× W_in (V, D)──▶  隐藏层 u (D,)  ──× W_out^T (D, V)──▶  全词表打分 logits (V,)
                            │                                      │
                       就是 in_emb                            就是 out_emb
                    (按中心词 ID 取行)                    (原本是 Linear(D, V) 输出层)
```

* **第一层权重 $W_{\text{in}}$（形状 $V \times D$）**：把中心词的 One-Hot 压成 $D$ 维向量 $u$。因为 `OneHot(c) @ W_in = W_in[c]`，代码里直接写成查表 **`in_emb`**。
* **第二层权重 $W_{\text{out}}$（形状 $V \times D$）**：原本是一个无偏置线性输出层 `nn.Linear(D, V, bias=False)`，用来拿 $u$ 和词表里所有 $V$ 个词做点积，再过 Softmax：

$$
P(w_o \mid w_c) = \frac{\exp(u_c \cdot v_o)}{\sum_{w=1}^{V} \exp(u_c \cdot v_w)}
$$

### 2.2 负采样（SGNS）如何把第二层也变成“查表”？

观察上面公式的分母：每次哪怕只更新一对 `("猫", "可爱的")`，全量 Softmax 都要把 $u_{\text{猫}}$ 和词表里**全部 $V = 6,400$ 个词**做点积、求指数、求和、反向传播——词表一大（比如 10 万词），训练直接龟速。

Mikolov 提出的 **负采样（Negative Sampling，简称 SGNS）** 换了一个极其聪明的思路：**不再问“在 6,400 个词里哪个是正确答案”，而是改成“做 $1 + K$ 道判断题”**：
* 对 1 个真实邻居 $p$（正样本）：希望模型判断“是一对”，即 $\sigma(u_c \cdot v_p) \to 1$；
* 随机抽 $K = 5$ 个无关词 $n_1, \dots, n_K$（负样本）：希望模型判断“不是一对”，即 $\sigma(u_c \cdot v_{n_k}) \to 0$。

这样一来，第二层权重 $W_{\text{out}}$ 根本不需要做完整的 $D \times V$ 矩阵乘法，**只需要按 ID 取出 1 个正样本行和 $K$ 个负样本行**，与 $u_c$ 逐个做点积即可！“按 ID 从 $W_{\text{out}}$ 中取行”，写成 PyTorch 代码就自然变成了第二张查表矩阵 **`out_emb`**。

### 2.3 既然负采样能排除自己，为什么不直接只用一张表？

这是一个非常敏锐的问题：**如果只维护一张 `(V, D)` 参数矩阵，每次把中心词和窗口里的邻居拉近、再随机抽几个没出现的词（排除自己）推远，不也能训吗？**

答案是：**完全能跑通，而且确实能训出词向量！** 但 Word2Vec 论文和主流实现依然坚持拆成 `in_emb` 和 `out_emb` 两张表，背后有两个非常实在的原因：

![为什么用两张表？单表共享 vs 双表解耦的语义空间对比](./images/ch02_ext_single_vs_dual_emb.svg)

1. **最通俗的原因：把“同类词”和“搭配词”分开，别揉成一团**
   * 看看这两种完全不同的语言关系：
     * **一阶共现（搭配词）**：`"猫"` 和 `"可爱的"`、`"睡觉"` 经常紧挨着出现，但它们不是同一类词（一个是名词，一个是形容词，一个是动词）；
     * **二阶相似（同类词）**：`"猫"` 和 `"狗"` 很少肩并肩直接挨着出现，但它们都经常搭配 `"可爱的"`、`"睡觉"`，在功能上可以互相替换。
   * **如果只用一张表 $W$**：为了让正样本 `("猫", "可爱的")` 点积变大，模型只能把 `W["猫"]` 和 `W["可爱的"]` 直接拉到同一个位置——结果名词 `"猫"`、形容词 `"可爱的"`、动词 `"睡觉"` 全挤在了一起，**搭配词和同类词混成一团**。
   * **如果拆成 `in_emb` 和 `out_emb` 两张表**：`in_emb["猫"]` 和 `in_emb["狗"]` 都拼命去靠近 `out_emb["可爱的"]`、`out_emb["睡觉"]` 这批共同的“上下文靶子”；而形容词 `"可爱的"` 在 `in_emb` 里的位置则由它自己的上下文决定。于是最终保留下来的 **`in_emb` 空间里，真正聚在一起的是可互换的同类词（猫、狗、兔子）**，做最近邻检索和向量类比（`北京 - 中国 + 法国 ≈ 巴黎`）效果干净得多。
   * 可以用一句大白话来记：**单表像把“人和他常去的地点”拴在同一个屋里；双表则让“常去同一批地点的人”自然站成一排。**

2. **线性代数上的表达力限制（进阶补充）**
   * 学术界后来证明（Levy & Goldberg, 2014），SGNS 本质上是在对语料的词共现互信息矩阵（PMI 矩阵）做低秩分解 $M_{\text{PMI}} \approx U V^T$。真实 PMI 矩阵包含大量负特征值（例如词和自己紧挨着极少出现，对角线元素很负）。
   * 如果强行只用一张表（$U = V = W$），那么 $W W^T$ 永远是**半正定矩阵（特征值全部 $\ge 0$）**，从数学上就无法精确拟合带负特征值的矩阵；拆成 $U$（`in_emb`）和 $V$（`out_emb`）两张表，才拥有拟合任意实矩阵的自由度。

训练完成后，通常直接保留 `in_emb` 作为最终词向量表（也可以取 `(in_emb + out_emb) / 2`），把 `out_emb` 丢掉即可。

> [!NOTE]
> **为什么主线第 2 章里说现代 LLM（MiniMind-3）反而能把 `embed_tokens` 和 `lm_head` 共享权重（Weight Tying）？**
> 因为 Word2Vec 的 `in_emb` 和 `out_emb` 之间**没有任何中间层**，是赤裸裸的直接点积，必须靠拆表来区分“输入角色”和“输出靶子”；而现代 LLM 的 `embed_tokens` 与 `lm_head` 之间夹了 N 层深度的 **Self-Attention + FFN**，输入向量经过层层非线性变换后早已充分解耦，因此既不会把搭配词和同类词揉成一团，也不受半正定限制，可以放心地共享权重省下一半参数。

---

## 3. SGNS 损失函数、点积直觉与训练张量流转

结合上面的“$1 + K$ 道二分类判断题”，单条正样本对 $(c, p)$ 配上 $K$ 个负样本 $\{n_1, \dots, n_K\}$ 的负对数似然损失为：

$$
\mathcal{L}_{\text{SGNS}} = -\log \sigma(u_c \cdot v_p) - \sum_{k=1}^{K} \log \sigma(-u_c \cdot v_{n_k})
$$

其中 $\sigma(x) = \frac{1}{1 + e^{-x}}$ 是 Sigmoid 函数：
* 当正样本点积 $u_c \cdot v_p \to +\infty$ 时，$\sigma(u_c \cdot v_p) \to 1$，$-\log \sigma(\cdot) \to 0$；
* 当负样本点积 $u_c \cdot v_{n_k} \to -\infty$ 时，$\sigma(-u_c \cdot v_{n_k}) \to 1$，$-\log \sigma(\cdot) \to 0$。

**为什么点积操作真的能把向量“拉近”或“推远”？**

* **几何上看**：$u \cdot v = \|u\|\,\|v\|\cos\theta$。增大点积就是在缩小两者的夹角 $\theta$（把方向转近）；减小点积就是在撑大夹角 $\theta$（把方向掰开，在高维空间里无关词最终大多停在接近 $90^\circ$ 正交的位置）。
* **梯度上看**：对上面损失函数直接求导并做一步梯度下降（设学习率为 $\eta$），中心词向量 $u_c$ 的更新公式直观得像物理里的受力分析：

$$
u_c^{\text{new}} = u_c \;+\; \eta \underbrace{\bigl(1 - \sigma(u_c \cdot v_p)\bigr)}_{> 0} \, v_p \;-\; \eta \sum_{k=1}^{K} \underbrace{\sigma(u_c \cdot v_{n_k})}_{> 0} \, v_{n_k}
$$

  * 正样本项是 **加号**（`+ 正数 × v_p`）：把 $u_c$ 沿着 $v_p$ 的方向挪近一小步（**引力**）；
  * 负样本项是 **减号**（`- 正数 × v_n`）：把 $u_c$ 沿着 $v_{n_k}$ 的反方向掰远一小步（**斥力**）。

把一个 Batch 里的 `B` 条样本并行放进 GPU 计算，完整张量流转如下：

![Skip-gram + 负采样（SGNS）单步前向与张量流转](./images/ch02_ext_sgns_flow.svg)

---

## 4. 仓库代码逐段拆解：`train_embedding_demo.py`

为了方便阅读，[train_embedding_demo.py](../steps/ch02_embedding/train_embedding_demo.py) 把最核心的训练函数 `train_word2vec()` 置顶，下半部分收纳数据缓存、样本构造与评测辅助函数。下面按模块逐一拆解。

### 4.1 核心训练循环：`train_word2vec()`

对照上图，训练循环里最核心的只有短短十几行：

```python
# 1) 维护两张 (V, D) 查表矩阵：in_emb 随机初始化，out_emb 零初始化便于平稳起步
in_emb = ManualTokenEmbedding(vocab_size, d_model).to(device)
out_emb = ManualTokenEmbedding(vocab_size, d_model, init_std=0.0).to(device)

# ... 每个 batch 内部 ...
# 2) 按词频分布为每个中心词随机抽取 K=5 个负样本 -> shape: (B, K)
n_ids = torch.multinomial(neg_weights, bsz * num_neg, replacement=True).view(bsz, num_neg)

# 3) 按 ID 查表取出词向量
u = in_emb(c_ids)      # (B, D)    中心词向量
v_pos = out_emb(p_ids) # (B, D)    正样本上下文向量
v_neg = out_emb(n_ids) # (B, K, D) 负样本上下文向量

# 4) 计算正/负样本点积相似度
pos_score = (u * v_pos).sum(dim=-1)                 # (B,)   越大越好（拉近）
neg_score = (v_neg * u.unsqueeze(1)).sum(dim=-1)    # (B, K) 越小越好（推远）

# 5) SGNS 二分类交叉熵损失（F.logsigmoid 比 log(sigmoid(x)) 数值更稳定）
loss = (-F.logsigmoid(pos_score) - F.logsigmoid(-neg_score).sum(dim=-1)).mean()
```

几个容易忽略的小细节：
* **为什么 `out_emb` 用全 0 初始化**：训练刚开始时 `u · v = 0`，$\sigma(0) = 0.5$，梯度幅度最均匀平滑；而 `in_emb` 必须随机初始化来打破对称性。
* **为什么用 `F.logsigmoid` 而不是 `torch.log(torch.sigmoid(...))`**：当点积很大或很小时，`sigmoid` 容易下溢成 `0` 导致 `log(0) = -inf` 出现 `NaN`，`F.logsigmoid` 在底层做了数值稳定化处理。
* **为什么 `u.unsqueeze(1)`**：`u` 的形状是 `(B, D)`，扩展成 `(B, 1, D)` 后就能利用广播机制与 `v_neg` 的 `(B, K, D)` 逐元素相乘，再沿最后一维 `sum(dim=-1)` 一次性算出 `(B, K)` 个负样本点积。

### 4.2 样本对构造与两大经典技巧：`build_skipgram_pairs()`

如果直接拿分词后的原始句子滑动窗口，效果会大打折扣——因为语料里充斥着 `的`、`，`、`。`、`是` 这类超高频停用词。脚本中忠实复现了 Word2Vec 论文里的两个经典技巧：

1. **高频词子采样（Subsampling of Frequent Words）**
   ```python
   # 频率 f(w) 越高于阈值 t=1e-4，保留概率越低
   keep_prob = (torch.sqrt(freqs / subsample_t) + 1.0) * (subsample_t / freqs)
   ```
   * 作用：按概率随机丢弃超高频停用词，不仅大幅减少了无效训练样本对、加速训练，还**等效拉大了实词之间的有效上下文窗口**，让 `"猫"` 更容易直接看到 `"动物"`、`"宠物"`，而不是整天只和 `"的"`、`"，"` 配对。

2. **负采样平滑分布（Unigram Distribution Raised to 0.75）**
   ```python
   neg_weights = counts.pow(0.75)
   neg_weights = (neg_weights / neg_weights.sum().clamp(min=1e-12)).float()
   ```
   * 作用：如果完全均匀抽负样本，高频词很少被推远；如果完全按原始词频抽，低频词又几乎抽不到。给词频加上 **$0.75$ 次方**是一个经验黄金折中，适度抬高低频词被抽中作为负样本的机会。

### 4.3 工程加速细节：`load_or_sample_tokens()`

5% 抽样语料包含 6.3 万条文本、超过 1,000 万个 Token。如果把 Python 的 `list[list[int]]` 直接序列化存盘，上千万个 Python `int` 对象会吃掉数 GB 内存、加载耗时数十秒。

脚本采用了 NLP 工程中经典的 **平铺张量 + 偏移索引（Flat Tokens + Offsets）** 方案：
* 所有句子的 Token ID 首尾相接平铺进一条连续的一维 `uint16` 张量 `tokens`（词表 $\le 65,535$ 时每个 Token 仅占 2 字节）；
* 另一条 `int64` 张量 `offsets` 记录每条句子的起止位置，第 `i` 条句子就是切片 `tokens[offsets[i] : offsets[i+1]]`；
* 落盘时先写 `.pt.tmp` 再原子替换（`tmp_path.replace(cache_path)`），防止中途 Ctrl+C 留下损坏缓存。二次运行时 `torch.load(..., weights_only=True)` 仅需几十毫秒。

### 4.4 语义效果评估：`evaluate_embedding()`

训练完成后，脚本从三个维度检验学出来的 128 维向量空间：
1. **词对余弦相似度**：对比训练前随机权重 `init_emb` 与训练后 `in_emb` 在同类词对、跨类词对上的余弦相似度变化；
2. **Top-5 最近邻检索**：把整张 `(6400, 128)` 权重矩阵按行 L2 归一化后，一次矩阵向量乘 `normed @ q` 即可算出查询词与全部 6,400 个词的余弦相似度，排除自身与特殊 Token 后取 `torch.topk`；
3. **向量加减类比**：先对所有词向量做 L2 归一化（消除词频差异造成的模长干扰），再计算 `target = normed[ia] - normed[ib] + normed[ic]` 并检索最近邻，验证 $\vec{\text{北京}} - \vec{\text{中国}} + \vec{\text{法国}} \approx \vec{\text{巴黎}}$ 等线性语义方向。

---

## 5. 动手复现与可尝试的小实验

直接运行脚本（首次运行会自动抽样、缓存并训练；后续运行默认直接加载已训练权重秒出评测结果）：

```bash
# 默认运行（首次训练约 5 分钟，之后秒级加载缓存结果）
uv run python steps/ch02_embedding/train_embedding_demo.py

# 复用已抽样的二进制语料缓存，重新训练权重
uv run python steps/ch02_embedding/train_embedding_demo.py --retrain

# 调整语料抽样比例与训练轮数（例如 1% 快速试跑 3 轮）
uv run python steps/ch02_embedding/train_embedding_demo.py --resample --sample-rate 0.01 --epochs 3
```

如果你想加深手感，可以修改脚本顶部的超参数做两组对照实验：
* **调大/调小 `WINDOW`**（如 `1` vs `5`）：小窗口更偏向学**词性与局部搭配**（如动词聚在一起），大窗口更偏向学**主题与领域相关性**（如 `电脑` 和 `代码` 更近）。
* **观察 `D_MODEL`**（如 `32` vs `128`）：维度过小时语义簇会拥挤在一起，类比推理命中率明显下降。

> 看完 Word2Vec 的完整训练机制后，可以回到主线章节 [Token Embedding：从离散符号到语义空间](./ch02_Embedding.md#3-从-word2vec-到现代-llmminimind-3的-embedding-层)，继续看现代大语言模型（MiniMind-3）是如何超越静态词向量并完成端到端演进的。
