"""第 2 章（第 2 节扩展实验）：在预训练语料 1% 子集上用 Skip-gram + 负采样训练 TokenEmbedding，
直观观察真实语料下同义词/同类词在向量空间中的聚集效果与最近邻检索。

说明：
- 复用第一章的 model/bpe_6400.json 与 dataset/pretrain_t2t_mini.jsonl（按 1% 均匀抽样）；
- 采用 Word2Vec 经典的 Skip-gram with Negative Sampling（SGNS），在 GPU 上数十秒内完成；
- 仅用于演示 Embedding 的语义聚集效应；实际搭 LLM 时只需随机初始化、随完整模型端到端训练。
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
from steps.ch02_embedding_pos.manual_embedding import DEFAULT_VOCAB_PATH, ManualTokenEmbedding


DEFAULT_DATASET = PROJECT_ROOT / "dataset" / "pretrain_t2t_mini.jsonl"
DEFAULT_SAVE_PATH = PROJECT_ROOT / ".cache" / "embeddings" / "word2vec_demo.pt"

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


def load_sampled_tokens(
    dataset_path: Path,
    tok: BPETokenizer,
    sample_rate: float = 0.01,
    seed: int = 42,
) -> tuple[list[list[int]], int]:
    """流式抽样预训练语料并编码为 Token ID 序列。"""
    rng = Random(seed)
    sequences: list[list[int]] = []
    total_tokens = 0
    with dataset_path.open("rb", buffering=8 * 1024 * 1024) as f:
        for raw_line in tqdm(f, desc="抽样并编码语料", unit="行"):
            if not raw_line.strip() or rng.random() >= sample_rate:
                continue
            text = json.loads(raw_line).get("text", "")
            if not text:
                continue
            ids = tok.encode(text)
            if len(ids) >= 2:
                sequences.append(ids)
                total_tokens += len(ids)
    return sequences, total_tokens


def build_training_data(
    sequences: list[list[int]],
    vocab_size: int,
    window: int = 2,
    subsample_t: float = 1e-4,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造 (中心词, 上下文词) 训练对与 unigram^0.75 负采样分布。"""
    counts = torch.zeros(vocab_size, dtype=torch.float64)
    for seq in sequences:
        for tid in seq:
            counts[tid] += 1

    total = counts.sum().item()
    # 高频词子采样概率（Word2Vec 标准做法，降低“的/，/。”等高频停用词对窗口的淹没）
    freqs = counts / max(total, 1.0)
    keep_prob = torch.where(
        freqs > 0,
        (torch.sqrt(freqs / subsample_t) + 1.0) * (subsample_t / freqs),
        torch.ones_like(freqs),
    ).clamp(max=1.0).tolist()

    rng = Random(seed)
    centers: list[int] = []
    contexts: list[int] = []
    for seq in tqdm(sequences, desc="构造上下文对", unit="条"):
        filtered = [tid for tid in seq if rng.random() < keep_prob[tid]]
        n = len(filtered)
        for i in range(n):
            c = filtered[i]
            left = max(0, i - window)
            right = min(n, i + window + 1)
            for j in range(left, right):
                if j != i:
                    centers.append(c)
                    contexts.append(filtered[j])

    neg_weights = counts.pow(0.75)
    neg_weights = neg_weights / neg_weights.sum().clamp(min=1e-12)
    return (
        torch.tensor(centers, dtype=torch.int32),
        torch.tensor(contexts, dtype=torch.int32),
        neg_weights.float(),
    )


def cosine_sim(emb: ManualTokenEmbedding, tok: BPETokenizer, word_a: str, word_b: str) -> float:
    ids_a, ids_b = tok.encode(word_a), tok.encode(word_b)
    assert len(ids_a) == 1 and len(ids_b) == 1, f"非单 Token 词: {word_a}={ids_a}, {word_b}={ids_b}"
    with torch.no_grad():
        va = emb.weight[ids_a[0]]
        vb = emb.weight[ids_b[0]]
        return F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item()


def format_token(tok: BPETokenizer, tid: int) -> str:
    raw = tok.id_to_token[tid]
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace").replace("\n", "\\n")
    if isinstance(raw, int):
        return repr(bytes([raw]))
    return str(raw)


def top_k_neighbors(
    emb: ManualTokenEmbedding,
    tok: BPETokenizer,
    word: str,
    k: int = 5,
) -> list[tuple[str, float]]:
    ids = tok.encode(word)
    if len(ids) != 1:
        return []
    tid = ids[0]
    with torch.no_grad():
        normed = F.normalize(emb.weight, dim=-1)
        sims = normed @ normed[tid]  # (V,)
        sims[tid] = -2.0
        # 屏蔽特殊 Token
        for st in tok.special_tokens:
            sims[tok.token_to_id[st]] = -2.0
        vals, idxs = torch.topk(sims, k=k)
    return [(format_token(tok, idx.item()), val.item()) for idx, val in zip(idxs, vals)]


def analogy(
    emb: ManualTokenEmbedding,
    tok: BPETokenizer,
    word_a: str,
    word_b: str,
    word_c: str,
    k: int = 5,
) -> list[tuple[str, float]]:
    """向量类比检索：vec(a) - vec(b) + vec(c) ≈ ?"""
    ids = [tok.encode(w) for w in (word_a, word_b, word_c)]
    if any(len(x) != 1 for x in ids):
        return []
    ia, ib, ic = (x[0] for x in ids)
    with torch.no_grad():
        normed = F.normalize(emb.weight, dim=-1)
        target = F.normalize(normed[ia] - normed[ib] + normed[ic], dim=0)
        sims = normed @ target  # (V,)
        for skip_id in (ia, ib, ic):
            sims[skip_id] = -2.0
        for st in tok.special_tokens:
            sims[tok.token_to_id[st]] = -2.0
        vals, idxs = torch.topk(sims, k=k)
    return [(format_token(tok, idx.item()), val.item()) for idx, val in zip(idxs, vals)]


def save_embedding(emb: ManualTokenEmbedding, path: Path) -> None:
    """保存训练好的词嵌入权重矩阵。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vocab_size": emb.weight.size(0),
        "d_model": emb.weight.size(1),
        "weight": emb.weight.detach().cpu(),
    }
    torch.save(payload, path)


def load_embedding(path: Path, device: torch.device) -> ManualTokenEmbedding:
    """加载已保存的词嵌入权重矩阵。"""
    payload = torch.load(path, map_location=device, weights_only=True)
    emb = ManualTokenEmbedding(payload["vocab_size"], payload["d_model"]).to(device)
    with torch.no_grad():
        emb.weight.copy_(payload["weight"].to(device))
    return emb


def main() -> None:
    parser = ArgumentParser(description="在预训练语料上训练/加载手写 TokenEmbedding 演示")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--save-path", type=Path, default=DEFAULT_SAVE_PATH, help="词嵌入权重保存/加载路径")
    parser.add_argument("--retrain", action="store_true", help="忽略已有权重，重新训练并覆盖保存")
    parser.add_argument("--sample-rate", type=float, default=0.05)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--num-neg", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query", nargs="+", default=None, help="指定若干单 Token 词查看 Top-5 最近邻")
    parser.add_argument("--analogy", nargs=3, metavar=("A", "B", "C"), default=None, help="计算 vec(A) - vec(B) + vec(C)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer.load(DEFAULT_VOCAB_PATH)

    before_sims: list[float] | None = None
    if args.save_path.exists() and not args.retrain:
        in_emb = load_embedding(args.save_path, device)
        print(f"已加载缓存词嵌入权重: {args.save_path}（shape={tuple(in_emb.weight.shape)}, 设备={device}）")
    else:
        t0 = perf_counter()
        sequences, total_tokens = load_sampled_tokens(args.dataset, tok, args.sample_rate, args.seed)
        print(f"抽样完成: {len(sequences):,} 条文本，共 {total_tokens:,} tokens | 设备: {device}")

        centers, contexts, neg_weights = build_training_data(
            sequences, tok.vocab_size, window=args.window, seed=args.seed
        )
        del sequences
        num_pairs = len(centers)
        print(f"训练上下文对: {num_pairs:,} 条，准备训练 {args.epochs} 轮...")

        # 输入词嵌入 + 输出上下文嵌入（全部使用极简手写版 ManualTokenEmbedding）
        in_emb = ManualTokenEmbedding(tok.vocab_size, args.d_model).to(device)
        out_emb = ManualTokenEmbedding(tok.vocab_size, args.d_model, init_std=0.0).to(device)
        before_sims = [cosine_sim(in_emb, tok, a, b) for a, b, _ in TEST_PAIRS]

        optimizer = torch.optim.Adam(list(in_emb.parameters()) + list(out_emb.parameters()), lr=args.lr)
        neg_weights_gpu = neg_weights.to(device)
        centers_gpu = centers.to(device)
        contexts_gpu = contexts.to(device)
        del centers, contexts

        num_batches = math.ceil(num_pairs / args.batch_size)
        for epoch in range(1, args.epochs + 1):
            perm = torch.randperm(num_pairs, device=device)
            total_loss = 0.0
            for b in range(num_batches):
                idx = perm[b * args.batch_size : (b + 1) * args.batch_size]
                c_ids = centers_gpu[idx].long()   # (B,)
                p_ids = contexts_gpu[idx].long()  # (B,)
                bsz = c_ids.size(0)

                n_ids = torch.multinomial(neg_weights_gpu, bsz * args.num_neg, replacement=True).view(bsz, args.num_neg)

                u = in_emb(c_ids)                                 # (B, D)
                v_pos = out_emb(p_ids)                            # (B, D)
                v_neg = out_emb(n_ids)                            # (B, K, D)

                pos_score = (u * v_pos).sum(dim=-1)               # (B,)
                neg_score = torch.bmm(v_neg, u.unsqueeze(-1)).squeeze(-1)  # (B, K)

                loss = (-F.logsigmoid(pos_score) - F.logsigmoid(-neg_score).sum(dim=-1)).mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            print(f"epoch {epoch}/{args.epochs} | avg_loss = {total_loss / num_batches:.4f}", flush=True)

        save_embedding(in_emb, args.save_path)
        print(f"\n训练完成（耗时 {perf_counter() - t0:.1f}s），权重已保存至 {args.save_path}")

    # 如果传了自定义查询参数，仅输出自定义查询结果
    if args.query or args.analogy:
        if args.query:
            print("\n=== 自定义词 Top-5 最近邻 ===")
            for word in args.query:
                neighbors = top_k_neighbors(in_emb, tok, word, k=5)
                if not neighbors:
                    print(f"{word}: （非单 Token，跳过）")
                    continue
                print(f"{word:4s} -> " + ", ".join(f"{w}({s:.3f})" for w, s in neighbors))
        if args.analogy:
            a, b, c = args.analogy
            results = analogy(in_emb, tok, a, b, c, k=5)
            print("\n=== 自定义向量类比 ===")
            if not results:
                print(f"{a}, {b}, {c} 中存在非单 Token 词，无法直接按单行向量运算")
            else:
                print(f"{a} - {b} + {c} ≈ " + ", ".join(f"{w}({s:.3f})" for w, s in results))
        return

    after_sims = [cosine_sim(in_emb, tok, a, b) for a, b, _ in TEST_PAIRS]

    print("\n=== 词对余弦相似度 ===")
    if before_sims is not None:
        print("| 词对 | 关系 | 训练前 | 训练后 |")
        print("| --- | --- | ---: | ---: |")
        for (a, b, rel), before, after in zip(TEST_PAIRS, before_sims, after_sims):
            print(f"| {a} vs {b} | {rel} | {before:+.4f} | {after:+.4f} |")
    else:
        print("| 词对 | 关系 | 余弦相似度 |")
        print("| --- | --- | ---: |")
        for (a, b, rel), after in zip(TEST_PAIRS, after_sims):
            print(f"| {a} vs {b} | {rel} | {after:+.4f} |")

    print("\n=== 随便挑几个词，看 Top-5 最近邻 ===")
    for word in QUERY_WORDS:
        neighbors = top_k_neighbors(in_emb, tok, word, k=5)
        if not neighbors:
            print(f"{word}: （非单 Token，跳过）")
            continue
        desc = ", ".join(f"{w}({s:.3f})" for w, s in neighbors)
        print(f"{word:4s} -> {desc}")

    print("\n=== 向量加减类比演示（vec(a) - vec(b) + vec(c)） ===")
    for a, b, c in ANALOGIES:
        results = analogy(in_emb, tok, a, b, c, k=5)
        if not results:
            continue
        desc = ", ".join(f"{w}({s:.3f})" for w, s in results)
        print(f"{a} - {b} + {c} ≈ {desc}")


if __name__ == "__main__":
    main()
