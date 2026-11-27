# 数据集说明 (Dataset Guide)

本项目用于分词器训练、预训练（Pretrain）、指令微调（SFT）和强化学习对齐（RL）的所有训练数据集，均整理自开源项目 [**MiniMind**](https://github.com/jingyaogong/minimind)（作者：[@jingyaogong](https://github.com/jingyaogong)）。感谢 MiniMind 对开源小模型生态做出的卓越贡献！

---

## ⚠️ 仓库存储策略说明

* **数据文件不纳入 Git 仓库**：为避免仓库体积过大，`dataset/` 目录下除本说明文档（`README.md`）外，所有的具体数据文件（如 `*.jsonl`）均已被 `.gitignore` 规则忽略，**不会被提交到版本库中**。
* **按需本地下载**：读者克隆代码后，需根据当前学习阶段，自行从下方提供的开源平台下载对应数据文件，并放置在本地的 `dataset/` 目录下即可。

---

## 📥 数据集下载地址

数据集已完整托管在 **ModelScope（魔搭社区，国内推荐）** 与 **Hugging Face**：

| 平台                         | 仓库地址                                                                                              | 说明                       |
| :--------------------------- | :---------------------------------------------------------------------------------------------------- | :------------------------- |
| **ModelScope（魔搭）** | [gongjy/minimind_dataset](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files)            | 国内网络直连，下载速度快   |
| **Hugging Face**       | [jingyaogong/minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main) | 海外或有合适网络环境时使用 |

> **提示**：全量数据集总大小超过 25GB，**强烈建议不要通过 `git clone` 整个数据集仓库**。请根据下方说明，**单独下载所需的单个文件**即可。

---

## 🗂️ 数据集构成与目录结构

下载后的文件请直接放置在 `dataset/` 根目录下，建议结构如下：

```text
dataset/
├── README.md                      # 本说明文档（唯一纳入版本控制的文件）
│
├── pretrain_t2t_mini.jsonl        # 约 1.2 GB 
├── pretrain_t2t.jsonl             # 约 10.0 GB 
│
├── sft_t2t_mini.jsonl             # 约 1.6 GB 
├── sft_t2t.jsonl                  # 约 14.0 GB
│
├── dpo.jsonl                      # 约 53 MB  
├── rlaif.jsonl                    # 约 24 MB  
├── agent_rl.jsonl                 # 约 86 MB  
└── agent_rl_math.jsonl            # 约 18 MB  
```

---

## 🔍 数据集功能详解与格式

### 1. 预训练数据 (Pretrain)

* **对应章节**：第 1 章（Tokenizer 构建与压缩率评测）、第 8 章（Pretrain 预训练实战）
* **文件版本**：
  * `pretrain_t2t_mini.jsonl`（~1.2GB，约 127 万条）：轻量版本，单卡 GPU 或少量内存下即可快速跑通训练与分词评测。
  * `pretrain_t2t.jsonl`（~10GB）：全量主线预训练数据，用于完整训练具备通用语言理解与续写能力的基础模型。
* **数据格式**：每行一条 JSON，字段为 `text`：
  ```json
  {"text": "如何才能摆脱拖延症？治愈拖延症并不容易，但以下建议可能有所帮助。"}
  {"text": "清晨的阳光透过窗帘洒进房间，桌上的书页被风轻轻翻动。"}
  ```

### 2. 指令微调数据 (SFT)

* **对应章节**：第 9 章（SFT 监督微调、Loss Mask 与 LoRA）
* **文件版本**：
  * `sft_t2t_mini.jsonl`（~1.6GB）：轻量对话数据，涵盖日常问答、角色扮演与基础指令。
  * `sft_t2t.jsonl`（~14GB）：全量 SFT 数据，进一步混入了高质量思考推理（Reasoning）与工具调用（Tool Use）样本。
* **数据格式**：标准多轮对话结构（含角色标签）：
  ```json
  {
    "conversations": [
      {"role": "user", "content": "你好"},
      {"role": "assistant", "content": "你好！请问有什么我可以帮您的？"}
    ]
  }
  ```

### 3. 强化学习与偏好对齐数据 (RL / Alignment)

* **对应章节**：第 10 章（偏好对齐与强化学习进阶）
* **文件版本**：
  * `dpo.jsonl`（~53MB）：包含用户 Prompt 以及模型优劣成对输出（`chosen` 与 `rejected`），用于 DPO 直接偏好优化。
  * `rlaif.jsonl`（~24MB）/ `agent_rl.jsonl`（~86MB）：用于 PPO、GRPO 等强化学习与多轮 Agent 交互训练。
* **数据格式（以 DPO 为例）**：
  ```json
  {
    "chosen": [
      {"role": "user", "content": "如何学习编程？"},
      {"role": "assistant", "content": "建议先从 Python 等语法简洁的语言入手..."}
    ],
    "rejected": [
      {"role": "user", "content": "如何学习编程？"},
      {"role": "assistant", "content": "直接去背 C++ 标准文档就可以了。"}
    ]
  }
  ```

---

## 💡 推荐学习下载组合

1. **入门与轻量复现方案（强烈推荐 ✨）**
   * **只需下载两个文件**：`pretrain_t2t_mini.jsonl` 和 `sft_t2t_mini.jsonl`（合计不到 3GB）。
   * 可以在消费级单卡 GPU（甚至 CPU 演示）上快速完成分词器对比、预训练以及问答微调全闭环。
2. **进阶全量复现方案**
   * 下载全量 `pretrain_t2t.jsonl`、`sft_t2t.jsonl` 以及对齐文件，适合拥有多卡或充足算力进行长时间完整训练的读者。

---

## 🚀 单文件极速下载命令示例

### 方式一：使用 ModelScope CLI 下载单文件（国内推荐）

```bash
# 1. 安装 modelscope
pip install modelscope

# 2. 按需下载轻量预训练数据到 dataset/ 目录
modelscope download --dataset gongjy/minimind_dataset pretrain_t2t_mini.jsonl --local_dir ./dataset

# 3. 按需下载轻量 SFT 数据到 dataset/ 目录
modelscope download --dataset gongjy/minimind_dataset sft_t2t_mini.jsonl --local_dir ./dataset
```

### 方式二：使用 Hugging Face CLI 下载单文件

```bash
# 1. 安装 huggingface_hub
pip install huggingface_hub

# 2. 按需下载
huggingface-cli download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl --repo-type dataset --local-dir ./dataset
huggingface-cli download jingyaogong/minimind_dataset sft_t2t_mini.jsonl --repo-type dataset --local-dir ./dataset
```
