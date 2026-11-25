# mini-llm-from-zero

> **从零构建大语言模型（LLM）**：顺着数据处理流水线逐个搭建简化版组件，拼出可运行主线，遇到瓶颈时迭代升级，最终对齐 [MiniMind-3](https://github.com/jingyaogong/minimind) 的工程实现。

本项目是一套“边学边写、文章与代码同步演进”的开源学习专栏。它面向具备基础 Python 编程能力和一般理工科本科数学水平（线性代数、概率论、微积分/链式法则）的开发者，希望用最直观、无黑盒的方式，把现代大语言模型从第一行代码搭到完整训练与对齐。

## 💡 为什么写这个项目？

很多人在入门 LLM 时容易陷入两个极端：

* **调包侠困境**：直接调用高层框架接口，几行代码跑通了，但对内部张量形状（Shape）怎么变化、注意力掩码为何错位、位置编码如何起作用一知半解。
* **一上来就被工业级工程淹没**：直接阅读完整开源仓库时，分布式训练、各类优化技巧、复杂架构细节交织在一起，很难分清“主干逻辑”和“工程优化”。

因此，本系列采取了一种更符合认知与工程规律的**增量演进（Incremental Evolution）**路线：

1. **顺着数据处理流水线逐个造轮子**：从输入文本进入 Tokenizer 开始，一章只聚焦一个核心组件，先实现“够用、能看懂”的简化版。
2. **拼出最小可运行主线**：先把基础组件串联起来，让模型真正跑通前向推理与基础训练，建立全局直觉。
3. **遇到瓶颈时迭代升级**：当简化版在长上下文、显存/算力开销、表达能力或对齐效果上遇到限制时，再回头升级对应组件与训练方式（例如升级为 RoPE、GQA、KV Cache、RMSNorm、SwiGLU、MoE，以及 SFT Loss Mask、LoRA 与偏好对齐），最终收束对齐到 [MiniMind-3](https://github.com/jingyaogong/minimind)（对齐 Qwen3 / Qwen3-MoE 架构）的标准实现。

## 🛠️ 写码原则与技术边界

为了兼顾底层透明度与代码可读性，本项目遵循以下编码约定：

* **核心网络结构全部手写**：注意力分数与因果掩码、RoPE 旋转位置编码、GQA 分组查询注意力与 KV Cache、RMSNorm、SwiGLU、MoE 路由与专家分发、Next-Token 错位交叉熵、LoRA 低秩旁路等均基于基础张量运算手工编写，并在关键步骤标注张量维度（Shape）。
* **充分利用计算底座与基础积木**：直接使用 PyTorch 的张量操作、矩阵乘法、自动求导（Autograd）、设备与混合精度管理，以及 `nn.Module`、`nn.Parameter`、`nn.Embedding`、`nn.Linear`、`F.softmax`、`F.cross_entropy` 等基础组件，避免把精力耗散在重复造基础算子或手写底层 CUDA 上。
* **拒绝高层黑盒封装**：不使用 `nn.Transformer`、`nn.MultiheadAttention` 或高层预训练模型库接口，确保每一处数据流转都清晰可见。

## 🗺️ 系列章节目录

全系列共分为四个阶段（共 10 章），每章配套一篇深度博客与可独立运行的代码：

### 第一阶段：顺着流水线逐件写“简化版”

> **阶段目标**：搞清楚每个模块的输入输出、数学直觉与张量维度流转，先搭出能跑通的最小模型。

| 状态 | 章节 | 核心内容与动手目标 | 对应文章 | 对应代码 |
| :--- | :--- | :--- | :--- | :--- |
| ⬜ | **第 1 章：Tokenizer 与词表入门** | 对比传统 NLP 分词与 LLM 无先验切分，手写极简分词器与微型 BPE 合并逻辑，埋下 [MiniMind](https://github.com/jingyaogong/minimind) 词表与特殊 Token 伏笔 | `docs/01-tokenizer.md` | `steps/ch01_tokenizer/` |
| ⬜ | **第 2 章：Token Embedding 与位置表示** | 实现词嵌入查表与基础位置编码，追踪 `(B, L) -> (B, L, D)` 特征映射，埋下长上下文外推伏笔 | `docs/02-embedding-pos.md` | `steps/ch02_embedding_pos/` |
| ⬜ | **第 3 章：Self-Attention 与因果掩码** | 从零手写缩放点积注意力与下三角因果掩码，理解“不能偷看未来”的矩阵实现，埋下显存与推理效率伏笔 | `docs/03-attention.md` | `steps/ch03_attention/` |
| ⬜ | **第 4 章：Norm、FFN 与最小可运行模型** | 搭出基础归一化、MLP 与残差连接，组装精简版 Decoder-Only 模型并跑通极小语料上的训练闭环 | `docs/04-mvp-model.md` | `steps/ch04_mvp_model/` |

### 第二阶段：组件升级与架构对齐

> **阶段目标**：直面简化版在长上下文、显存、速度与表达能力上的瓶颈，逐步升级为现代主流架构，对齐 [MiniMind-3](https://github.com/jingyaogong/minimind)。

| 状态 | 章节 | 核心内容与动手目标 | 对应文章 | 对应代码 |
| :--- | :--- | :--- | :--- | :--- |
| ⬜ | **第 5 章：注意力与位置编码升级** | 引入旋转位置编码（RoPE）、分组查询注意力（GQA）与 KV Cache，解决长序列、分组共享与推理复用问题 | `docs/05-upgrade-attn-rope.md` | `minimind3/attn_rope.py` |
| ⬜ | **第 6 章：Norm、FFN 与 MoE 升级** | 用 RMSNorm 替代传统 LayerNorm，用门控 SwiGLU 升级前馈网络，并实现 MoE 路由与稀疏激活计算，对齐 [MiniMind-3](https://github.com/jingyaogong/minimind) 核心层 | `docs/06-upgrade-norm-moe.md` | `minimind3/norm_moe.py` |
| ⬜ | **第 7 章：组装完整 MiniMind-3 与推理** | 整合模型配置、词表与输出头，实现温度采样与 Top-p 解码，对照 [MiniMind-3](https://github.com/jingyaogong/minimind) 标准结构完成前向与推理校验 | `docs/07-assemble-infer.md` | `minimind3/model.py` |

### 第三阶段：让模型学会“说话与遵循指令”

> **阶段目标**：打通从无监督语言建模到指令对话微调的训练全流程。

| 状态 | 章节 | 核心内容与动手目标 | 对应文章 | 对应代码 |
| :--- | :--- | :--- | :--- | :--- |
| ⬜ | **第 8 章：Pretrain 预训练** | 手写错位标签构造、交叉熵损失与训练主循环（设备、精度、梯度累积、学习率调度），完成基础预训练实战 | `docs/08-pretrain.md` | `steps/ch08_pretrain/` |
| ⬜ | **第 9 章：SFT、Loss Mask 与 LoRA** | 针对对话格式与微调开销调整训练方式，拆解只对目标回复计算损失的 Loss Masking 机制，并从零手写 LoRA 模块 | `docs/09-sft-lora.md` | `minimind3/sft_lora.py` |

### 第四阶段：偏好对齐与进阶能力

> **阶段目标**：理解现代大模型后训练（Post-Training）的核心优化目标与强化学习机制。

| 状态 | 章节 | 核心内容与动手目标 | 对应文章 | 对应代码 |
| :--- | :--- | :--- | :--- | :--- |
| ⬜ | **第 10 章：偏好对齐与强化学习进阶** | 对比 DPO 直接偏好优化与 PPO / GRPO / CISPO 等组相对策略优化机制，结合工具调用与 Agentic RL 收束 [MiniMind-3](https://github.com/jingyaogong/minimind) 全链路 | `docs/10-alignment-rl.md` | `minimind3/rl_align.py` |

## 📂 仓库目录规划

```text
mini-llm-from-zero/
├── docs/                   # 系列博客 Markdown 原文（含数学直觉、Shape 推导与设计权衡）
│   ├── 01-tokenizer.md
│   └── ...
├── steps/                  # 按章节拆分的“简化版组件”与实验脚本（可直接独立运行）
│   ├── ch01_tokenizer/
│   └── ...
├── minillm/              # 经过逐步迭代升级后，最终对齐 MiniMind-3 标准实现的干净主干代码
│   ├── model.py
│   └── ...
├── scripts/                # 训练、微调与推理验证脚本
└── README.md
```

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/<your-username>/mini-llm-from-zero.git
cd mini-llm-from-zero
```

### 2. 环境准备

* Python >= 3.10
* PyTorch >= 2.0（前期基础组件章节在 CPU 上即可秒级运行，后续训练章节建议使用 CUDA GPU）

### 3. 跟随章节动手实践

建议先阅读 `docs/` 下的对应文章理解设计动机，再运行 `steps/` 中对应目录的代码观察输入输出与张量维度变化，最后对照 `minimind3/` 体会工程演进细节。

## 🙏 致谢与参考

* [**MiniMind**](https://github.com/jingyaogong/minimind)：本项目的重要工程参考与架构对齐目标，感谢其以极简、透明、纯 PyTorch 的方式完整呈现了从预训练到强化学习的 LLM 全链路。
* 感谢开源社区中所有致力于降低大模型底层学习门槛的开发者与技术作者。

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源，欢迎 Star、Fork 与交流讨论！