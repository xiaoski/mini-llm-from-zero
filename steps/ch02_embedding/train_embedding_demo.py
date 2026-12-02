"""第 2 章扩展实验：手写极简 Word2Vec（Skip-gram + 负采样），直观观察词向量的语义涌现。

阅读建议：
- 想看核心训练原理，直接阅读文件顶部的 `train_word2vec()`（不到 40 行核心代码）；
- 下半部分为语料抽样缓存、上下文对构造与语义评估的工程辅助函数，可按需查阅。

运行方式：
    uv run python steps/ch02_embedding/train_embedding_demo.py
    uv run python steps/ch02_embedding/train_embedding_demo.py --retrain    # 复用抽样缓存，重新训练权重
    uv run python steps/ch02_embedding/train_embedding_demo.py --resample   # 重新抽样语料并重新训练
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
from random import Random
import sys
from time import perf_counter

import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from steps.ch01_tokenizer.bpe_tokenizer import BPETokenizer
from steps.ch02_embedding.manual_embedding import DEFAULT_VOCAB_PATH, ManualTokenEmbedding


# ==================== 默认路径与超参数 ====================
DEFAULT_DATASET = PROJECT_ROOT / "dataset" / "pretrain_t2t_mini.jsonl"
CACHE_DIR = PROJECT_ROOT / ".cache" / "embeddings"
DEFAULT_WEIGHT_PATH = CACHE_DIR / "word2vec_demo.pt"

D_MODEL = 128        # 词向量维度（演示用 128 维，训练快且已足够涌现清晰语义）
WINDOW = 2           # 上下文滑动窗口半径（左右各看 2 个词）
NUM_NEG = 5          # 每个正样本配 5 个随机负样本
BATCH_SIZE = 16384   # 单步批大小
LR = 5e-3            # Adam 学习率
SEED = 42            # 随机种子（保证抽样与初始化可复现）


# ==================== 核心算法：Word2Vec（Skip-gram + 负采样）训练 ====================
def train_word2vec(
    centers: torch.Tensor,
    contexts: torch.Tensor,
    neg_weights: torch.Tensor,
    vocab_size: int,
    d_model: int,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = BATCH_SIZE,
    num_neg: int = NUM_NEG,
    lr: float = LR,
) -> tuple[ManualTokenEmbedding, ManualTokenEmbedding]:
    """用 Skip-gram + 负采样（SGNS）训练手写 ManualTokenEmbedding。

    核心思想（把 6,400 类 Softmax 转化为轻量的“拉近正样本 + 推远负样本”二分类）：
    - 维护两张 (V, D) 查表矩阵：中心词表 in_emb（记为 u）与上下文词表 out_emb（记为 v）；
    - 对每对真实共现的 (中心词 c, 上下文词 p)：希望点积 u_c · v_p 尽可能大（拉力）；
    - 对随机抽出的 K 个无关词 n_1..n_K：希望点积 u_c · v_{n_k} 尽可能小（推力）。
    """
    # in_emb 随机初始化（训练完成后作为最终词向量）；out_emb 零初始化便于平稳起步
    in_emb = ManualTokenEmbedding(vocab_size, d_model).to(device)
    out_emb = ManualTokenEmbedding(vocab_size, d_model, init_std=0.0).to(device)

    # 保存一份初始权重的拷贝，用于训练后对比“训练前 vs 训练后”的相似度变化
    init_emb = ManualTokenEmbedding(vocab_size, d_model).to(device)
    with torch.no_grad():
        init_emb.weight.copy_(in_emb.weight)

    optimizer = torch.optim.Adam(list(in_emb.parameters()) + list(out_emb.parameters()), lr=lr)

    # 数据整体放到目标设备，省去每个 batch 的 CPU -> GPU 搬运开销
    centers = centers.to(device)
    contexts = contexts.to(device)
    neg_weights = neg_weights.to(device)
    num_pairs = len(centers)
    num_batches = math.ceil(num_pairs / batch_size)

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(num_pairs, device=device)  # 每轮打乱样本顺序
        total_loss = 0.0

        for b in range(num_batches):
            # 1) 取出本批次的正样本对：(中心词 c_ids, 真实上下文词 p_ids)
            idx = perm[b * batch_size : (b + 1) * batch_size]
            c_ids = centers[idx].long()   # (B,)
            p_ids = contexts[idx].long()  # (B,)
            bsz = c_ids.size(0)

            # 2) 按词频分布为每个中心词随机抽取 K 个无关词作为负样本
            n_ids = torch.multinomial(neg_weights, bsz * num_neg, replacement=True).view(bsz, num_neg)  # (B, K)

            # 3) 按 ID 查表取出词向量
            u = in_emb(c_ids)      # (B, D)    中心词向量
            v_pos = out_emb(p_ids) # (B, D)    正样本上下文向量
            v_neg = out_emb(n_ids) # (B, K, D) 负样本上下文向量

            # 4) 计算中心词与正/负样本的点积相似度
            pos_score = (u * v_pos).sum(dim=-1)                 # (B,)   越大越好（拉近）
            neg_score = (v_neg * u.unsqueeze(1)).sum(dim=-1)    # (B, K) 越小越好（推远）

            # 5) SGNS 二分类交叉熵损失：
            #    pos_score -> +∞ 时 -log(sigmoid(pos_score)) -> 0
            #    neg_score -> -∞ 时 -log(sigmoid(-neg_score)) -> 0
            loss = (-F.logsigmoid(pos_score) - F.logsigmoid(-neg_score).sum(dim=-1)).mean()

            # 6) 反向传播，微调被查表命中的那些行向量
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"epoch {epoch}/{epochs} | avg_loss = {total_loss / num_batches:.4f}", flush=True)

    return in_emb, init_emb


# ==============================================================================
# 以下为数据缓存、样本构造与语义评估辅助函数（工程细节，可按需阅读）
# ==============================================================================

TEST_PAIRS = [
    ("北京", "上海", "同类（城市）"),
    ("中国", "日本", "同类（国家）"),
    ("猫", "狗", "同类（动物）"),
    ("苹果", "香蕉", "同类（水果）"),
    ("开心", "高兴", "同义词"),
    ("学习", "工作", "相关动词"),
    ("猫", "北京", "跨类（无关）"),
    ("苹果", "工作", "跨类（无关）"),
    ("开心", "日本", "跨类（无关）"),
]
QUERY_WORDS = ["北京", "中国", "猫", "苹果", "学习", "开心", "电脑"]
ANALOGIES = [
    ("北京", "中国", "法国"),
    ("北京", "中国", "美国"),
    ("上海", "中国", "法国"),
    ("上海", "中国", "美国"),
    ("巴黎", "法国", "中国"),
    ("纽约", "美国", "法国"),
    ("巴黎", "法国", "美国"),
]


# -------------------- 辅助 1：语料抽样与二进制张量缓存 --------------------
def load_or_sample_tokens(
    dataset_path: Path,
    tok: BPETokenizer,
    sample_rate: float = 0.05,
    seed: int = SEED,
    resample: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按比例抽样语料并分词，使用 torch.save / torch.load 缓存平铺的二进制张量。

    为什么存成 (tokens, offsets) 两个一维张量，而不是直接存 Python 的 list[list[int]]？
    - 所有句子首尾相接平铺进连续的 uint16/int32 张量 tokens（词表 <= 65535 时每词仅 2 字节）；
    - offsets 记录每条句子在 tokens 中的起止下标，第 i 条句子即 tokens[offsets[i] : offsets[i+1]]；
    - 相比 pickle 序列化上千万个 Python int 对象，torch.load 读取连续二进制张量只需几十毫秒。
    """
    rate_tag = f"{sample_rate:g}".replace(".", "p")
    cache_path = CACHE_DIR / f"sampled_{dataset_path.stem}_r{rate_tag}_s{seed}.pt"

    # 1. 优先命中二进制缓存（weights_only=True 仅加载纯张量数据，安全且极快）
    if cache_path.exists() and not resample:
        t0 = perf_counter()
        cached = torch.load(cache_path, weights_only=True)
        tokens, offsets = cached["tokens"], cached["offsets"]
        size_mb = cache_path.stat().st_size / (1024 * 1024)
        print(
            f"命中抽样缓存: {cache_path}（{len(offsets) - 1:,} 条文本，"
            f"{len(tokens):,} tokens，{size_mb:.1f} MB，耗时 {perf_counter() - t0:.2f}s）"
        )
        return tokens, offsets

    # 2. 缓存未命中：流式读取 JSONL，按 sample_rate 随机抽样并执行 BPE 编码
    t0 = perf_counter()
    rng = Random(seed)
    token_dtype = torch.uint16 if tok.vocab_size <= 65535 else torch.int32
    chunks: list[torch.Tensor] = []  # 分块暂存为紧凑张量，降低抽样期内存占用
    buf: list[int] = []
    offset_list: list[int] = [0]
    total_tokens = 0

    with dataset_path.open("rb", buffering=8 * 1024 * 1024) as f:
        for raw_line in tqdm(f, desc="抽样并分词", unit="行"):
            if not raw_line.strip() or rng.random() >= sample_rate:
                continue
            text = json.loads(raw_line).get("text", "")
            if not text:
                continue
            ids = tok.encode(text)
            if len(ids) >= 2:  # 至少 2 个 Token 才能构成 (中心词, 上下文词) 对
                buf.extend(ids)
                total_tokens += len(ids)
                offset_list.append(total_tokens)
                if len(buf) >= 500_000:
                    chunks.append(torch.tensor(buf, dtype=token_dtype))
                    buf.clear()

    if buf:
        chunks.append(torch.tensor(buf, dtype=token_dtype))
    tokens = torch.cat(chunks) if chunks else torch.empty(0, dtype=token_dtype)
    offsets = torch.tensor(offset_list, dtype=torch.int64)

    # 3. 写入二进制缓存（先写临时文件再原子替换，防止中断留下残缺文件）
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".pt.tmp")
    torch.save({"tokens": tokens, "offsets": offsets}, tmp_path)
    tmp_path.replace(cache_path)

    size_mb = cache_path.stat().st_size / (1024 * 1024)
    print(
        f"抽样完成并缓存至: {cache_path}（{len(offsets) - 1:,} 条文本，"
        f"{len(tokens):,} tokens，{size_mb:.1f} MB，耗时 {perf_counter() - t0:.1f}s）"
    )
    return tokens, offsets


# -------------------- 辅助 2：构造 Skip-gram 上下文对与负采样分布 --------------------
def build_skipgram_pairs(
    tokens: torch.Tensor,
    offsets: torch.Tensor,
    vocab_size: int,
    window: int = WINDOW,
    subsample_t: float = 1e-4,
    seed: int = SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """根据抽样 Token 序列构造：
    1. centers / contexts：所有 (中心词, 真实上下文词) 正样本对；
    2. neg_weights：按词频的 0.75 次方平滑后的负采样概率分布。
    """
    # 1. 向量化统计词频（每个 Token 在抽样语料中出现了多少次）
    counts = torch.bincount(tokens.to(torch.int64), minlength=vocab_size).double()
    freqs = counts / counts.sum().clamp(min=1.0)

    # 2. 高频词子采样（Word2Vec 经典技巧）：
    #    频率越高的停用词（如“的/，/。”）保留概率越低，避免它们淹没实词之间的语义共现。
    #    公式：P_keep(w) = (sqrt(f(w) / t) + 1) * (t / f(w))
    keep_prob = torch.where(
        freqs > 0,
        (torch.sqrt(freqs / subsample_t) + 1.0) * (subsample_t / freqs),
        torch.ones_like(freqs),
    ).clamp(max=1.0).tolist()

    # 3. 在每条句子上滑动窗口，生成 (中心词, 左右 window 内的上下文词) 正样本对
    rng = Random(seed)
    all_tokens = tokens.tolist()
    all_offsets = offsets.tolist()
    centers: list[int] = []
    contexts: list[int] = []

    for seq_idx in tqdm(range(len(all_offsets) - 1), desc="构造上下文对", unit="条"):
        seq = all_tokens[all_offsets[seq_idx] : all_offsets[seq_idx + 1]]
        # 按 keep_prob 随机丢弃部分超高频词
        filtered = [tid for tid in seq if rng.random() < keep_prob[tid]]
        n = len(filtered)
        for i, center in enumerate(filtered):
            left = max(0, i - window)
            right = min(n, i + window + 1)
            for j in range(left, right):
                if j != i:
                    centers.append(center)
                    contexts.append(filtered[j])

    # 4. 负采样分布：P_neg(w) ∝ count(w)^0.75（0.75 次方适度抬高低频词被抽中的机会）
    neg_weights = counts.pow(0.75)
    neg_weights = (neg_weights / neg_weights.sum().clamp(min=1e-12)).float()

    return (
        torch.tensor(centers, dtype=torch.int32),
        torch.tensor(contexts, dtype=torch.int32),
        neg_weights,
    )


# -------------------- 辅助 3：语义效果评估（余弦相似度 / 最近邻 / 向量类比） --------------------
def token_str(tok: BPETokenizer, tid: int) -> str:
    """将 Token ID 还原为可读文本。"""
    raw = tok.id_to_token[tid]
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace").replace("\n", "\\n")
    return repr(bytes([raw])) if isinstance(raw, int) else str(raw)


def cosine_sim(emb: ManualTokenEmbedding, tok: BPETokenizer, word_a: str, word_b: str) -> float:
    """计算两个单 Token 词向量之间的余弦相似度。"""
    ia, ib = tok.encode(word_a)[0], tok.encode(word_b)[0]
    with torch.no_grad():
        return F.cosine_similarity(emb.weight[ia], emb.weight[ib], dim=0).item()


def search_nearest(
    emb: ManualTokenEmbedding,
    tok: BPETokenizer,
    query_vec: torch.Tensor,
    exclude_ids: tuple[int, ...],
    k: int = 5,
) -> list[tuple[str, float]]:
    """在词表所有词向量中，检索与 query_vec 余弦相似度最高的 Top-K 个词。"""
    with torch.no_grad():
        normed = F.normalize(emb.weight, dim=-1)               # (V, D) 单位向量
        q = F.normalize(query_vec, dim=0)                      # (D,)
        sims = normed @ q                                      # (V,)   全部词的余弦相似度
        for skip_id in exclude_ids:
            sims[skip_id] = -2.0                               # 排除查询词自身
        for st in tok.special_tokens:
            sims[tok.token_to_id[st]] = -2.0                   # 屏蔽特殊控制 Token
        vals, idxs = torch.topk(sims, k=k)
    return [(token_str(tok, i.item()), v.item()) for i, v in zip(idxs, vals)]


def evaluate_embedding(
    emb: ManualTokenEmbedding,
    tok: BPETokenizer,
    init_emb: ManualTokenEmbedding | None = None,
) -> None:
    """打印训练成果：词对相似度、Top-5 最近邻、向量加减类比。"""
    print("\n=== 1. 词对余弦相似度 ===")
    if init_emb is not None:
        print("| 词对 | 关系 | 训练前 | 训练后 |")
        print("| --- | --- | ---: | ---: |")
        for a, b, rel in TEST_PAIRS:
            print(f"| {a} vs {b} | {rel} | {cosine_sim(init_emb, tok, a, b):+.4f} | {cosine_sim(emb, tok, a, b):+.4f} |")
    else:
        print("| 词对 | 关系 | 余弦相似度 |")
        print("| --- | --- | ---: |")
        for a, b, rel in TEST_PAIRS:
            print(f"| {a} vs {b} | {rel} | {cosine_sim(emb, tok, a, b):+.4f} |")

    print("\n=== 2. Top-5 最近邻检索 ===")
    for word in QUERY_WORDS:
        ids = tok.encode(word)
        if len(ids) != 1:
            continue
        tid = ids[0]
        neighbors = search_nearest(emb, tok, emb.weight[tid], exclude_ids=(tid,))
        print(f"{word:4s} -> " + ", ".join(f"{w}({s:.3f})" for w, s in neighbors))

    print("\n=== 3. 向量加减类比（vec(a) - vec(b) + vec(c) ≈ ?） ===")
    with torch.no_grad():
        normed = F.normalize(emb.weight, dim=-1)
    for a, b, c in ANALOGIES:
        ids = [tok.encode(w) for w in (a, b, c)]
        if any(len(x) != 1 for x in ids):
            continue
        ia, ib, ic = (x[0] for x in ids)
        target = normed[ia] - normed[ib] + normed[ic]
        results = search_nearest(emb, tok, target, exclude_ids=(ia, ib, ic))
        print(f"{a} - {b} + {c} ≈ " + ", ".join(f"{w}({s:.3f})" for w, s in results))


def main() -> None:
    parser = ArgumentParser(description="Word2Vec（Skip-gram + 负采样）极简教学演示")
    parser.add_argument("--sample-rate", type=float, default=0.05, help="语料抽样比例（默认 5%%）")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数（默认 5）")
    parser.add_argument("--retrain", action="store_true", help="重新训练权重（默认复用抽样二进制缓存）")
    parser.add_argument("--resample", action="store_true", help="忽略已有抽样缓存，重新抽样分词并重新训练")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer.load(DEFAULT_VOCAB_PATH)

    init_emb: ManualTokenEmbedding | None = None
    if DEFAULT_WEIGHT_PATH.exists() and not args.retrain and not args.resample:
        # 直接加载已训练好的权重（仅加载纯张量，毫秒级完成）
        payload = torch.load(DEFAULT_WEIGHT_PATH, map_location=device, weights_only=True)
        in_emb = ManualTokenEmbedding(payload["vocab_size"], payload["d_model"]).to(device)
        with torch.no_grad():
            in_emb.weight.copy_(payload["weight"])
        print(f"已加载缓存词嵌入权重: {DEFAULT_WEIGHT_PATH}（shape={tuple(in_emb.weight.shape)}, 设备={device}）")
    else:
        t0 = perf_counter()
        # 步骤 1：读取或生成抽样二进制缓存
        tokens, offsets = load_or_sample_tokens(
            DEFAULT_DATASET, tok, sample_rate=args.sample_rate, seed=SEED, resample=args.resample
        )
        # 步骤 2：构造 Skip-gram 上下文正样本对与负采样权重
        centers, contexts, neg_weights = build_skipgram_pairs(tokens, offsets, tok.vocab_size)
        del tokens, offsets
        print(f"训练上下文对: {len(centers):,} 条 | 设备: {device} | 开始训练 {args.epochs} 轮...")

        # 步骤 3：SGNS 训练
        in_emb, init_emb = train_word2vec(
            centers, contexts, neg_weights, tok.vocab_size, D_MODEL, device, epochs=args.epochs
        )

        # 保存训练好的词嵌入矩阵，下次运行可直接加载查看效果
        DEFAULT_WEIGHT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"vocab_size": tok.vocab_size, "d_model": D_MODEL, "weight": in_emb.weight.detach().cpu()},
            DEFAULT_WEIGHT_PATH,
        )
        print(f"\n训练完成（耗时 {perf_counter() - t0:.1f}s），权重已保存至 {DEFAULT_WEIGHT_PATH}")

    # 步骤 4：检验词向量空间里的语义聚集与类比效果
    evaluate_embedding(in_emb, tok, init_emb)


if __name__ == "__main__":
    main()
