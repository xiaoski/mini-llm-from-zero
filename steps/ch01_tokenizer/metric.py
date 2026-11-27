"""在相同的数据划分上比较字符级、字节级和字节级 BPE 分词器。"""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

if __package__:
    from .bpe_tokenizer import BPETokenizer, VocabularySizeError
    from .byte_tokenizer import ByteTokenizer
    from .char_tokenizer import CharTokenizer
else:
    from bpe_tokenizer import BPETokenizer, VocabularySizeError
    from byte_tokenizer import ByteTokenizer
    from char_tokenizer import CharTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET = PROJECT_ROOT / "dataset" / "pretrain_t2t_mini.jsonl"
DEFAULT_VOCAB_CACHE = PROJECT_ROOT / ".cache" / "tokenizers"
SEED = 42
VOCAB_RATIO = 0.01
TEST_RATIO = 0.002
MIN_FREQ = 1
BPE_MIN_FREQ = 2
BPE_TARGET_VOCAB_SIZE = 1024
REPEATS = 3


def sample_texts(path: Path) -> tuple[list[str], list[str], int]:
    if not (0 < VOCAB_RATIO <= 1 and 0 < TEST_RATIO <= 1 and VOCAB_RATIO + TEST_RATIO <= 1):
        raise ValueError("建表和测量比例必须大于 0，且总和不能超过 1")

    # 先统计行数，再抽取行号。第二遍只解析被抽中的 JSON。
    with path.open("rb") as file:
        total = sum(1 for _ in file)
        vocab_count = int(total * VOCAB_RATIO)
        test_count = int(total * TEST_RATIO)
        if not vocab_count or not test_count:
            raise ValueError("按当前比例取整后，建表集和测量集都需要至少一条语料")
        sampled = Random(SEED).sample(range(total), vocab_count + test_count)
        vocab_indices = set(sampled[:vocab_count])
        test_indices = set(sampled[vocab_count:])

        vocab_texts = []
        test_texts = []
        file.seek(0)
        for index, line in enumerate(file):
            if index in vocab_indices:
                vocab_texts.append(json.loads(line)["text"])
            elif index in test_indices:
                test_texts.append(json.loads(line)["text"])

    if not any(vocab_texts) or not any(test_texts):
        raise ValueError("建表集和测量集都需要至少一条非空文本")
    return vocab_texts, test_texts, total


def measure(
    tokenizer: CharTokenizer | ByteTokenizer, texts: list[str]
) -> dict[str, str]:
    encoded = [tokenizer.encode(text) for text in texts]
    restored = [tokenizer.decode(ids) for ids in encoded]

    char_count = sum(len(text) for text in texts)
    byte_count = sum(len(text.encode("utf-8")) for text in texts)
    token_count = sum(map(len, encoded))
    used_ids = {token_id for ids in encoded for token_id in ids}
    special_ids = {tokenizer.token_to_id[token] for token in tokenizer.special_tokens}
    ordinary_vocab_size = tokenizer.vocab_size - len(special_ids)
    unknown_count = sum(ids.count(tokenizer.unk_id) for ids in encoded)
    exact_matches = sum(original == decoded for original, decoded in zip(texts, restored))

    start = perf_counter()
    for _ in range(REPEATS):
        for text in texts:
            tokenizer.encode(text)
    encode_seconds = perf_counter() - start

    start = perf_counter()
    for _ in range(REPEATS):
        for ids in encoded:
            tokenizer.decode(ids)
    decode_seconds = perf_counter() - start

    return {
        "词表大小（含特殊 Token）": str(tokenizer.vocab_size),
        "字符压缩率（字符数 / Token 数）": f"{char_count / token_count:.3f}×",
        "字节压缩率（字节数 / Token 数）": f"{byte_count / token_count:.3f}×",
        "词表利用率（普通 Token）": f"{len(used_ids - special_ids) / ordinary_vocab_size:.2%}",
        "未知 Token 率": f"{unknown_count / token_count:.2%}",
        "编解码还原率（逐条完全匹配）": f"{exact_matches / len(texts):.2%}",
        "编码吞吐量（输出 Token/s）": f"{token_count * REPEATS / encode_seconds:,.0f}",
        "解码吞吐量（输入 Token/s）": f"{token_count * REPEATS / decode_seconds:,.0f}",
    }


def main(vocab_cache: Path | None = DEFAULT_VOCAB_CACHE) -> None:
    vocab_texts, test_texts, total = sample_texts(DATASET)
    print(
        f"语料：{DATASET.name} 共 {total:,} 条，随机抽取 "
        f"{len(vocab_texts):,} 条建表（{VOCAB_RATIO:.2%}）和 "
        f"{len(test_texts):,} 条测量（{TEST_RATIO:.2%}），"
        f"两组互不重叠（seed={SEED}, min_freq={MIN_FREQ}）",
        flush=True,
    )
    print(f"BPE 目标词表大小 {BPE_TARGET_VOCAB_SIZE:,}，最低合并频次 {BPE_MIN_FREQ}", flush=True)
    if vocab_cache is not None:
        # 缓存与实际用于建表的文本及参数绑定。
        settings = {
            "char_min_freq": MIN_FREQ,
            "bpe_min_freq": BPE_MIN_FREQ,
            "bpe_target_vocab_size": BPE_TARGET_VOCAB_SIZE,
            "bpe_pattern": BPETokenizer.DEFAULT_PATTERN,
            "special_tokens": list(ByteTokenizer.DEFAULT_SPECIAL_TOKENS),
        }
        digest = sha256(json.dumps(settings).encode())
        for text in vocab_texts:
            raw = text.encode("utf-8", errors="surrogatepass")
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
        vocab_cache = vocab_cache / digest.hexdigest()
        vocab_cache.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, str]] = {}
    for tokenizer_class in (CharTokenizer, ByteTokenizer, BPETokenizer):
    # for tokenizer_class in [CharTokenizer]:
        name = tokenizer_class.__name__
        cache_path = vocab_cache / f"{name}.json" if vocab_cache is not None else None
        tokenizer = None
        if cache_path is not None:
            try:
                tokenizer = tokenizer_class.load(cache_path)
            except FileNotFoundError:
                pass
            else:
                print(f"{name} 已加载缓存词表 {cache_path}", flush=True)

        if tokenizer is None:
            tokenizer = tokenizer_class()
            print(f"正在建表 {name}", flush=True)
            if isinstance(tokenizer, BPETokenizer):
                try:
                    tokenizer.build_vocab(
                        vocab_texts,
                        min_freq=BPE_MIN_FREQ,
                        target_vocab_size=BPE_TARGET_VOCAB_SIZE,
                        show_progress=True,
                    )
                except VocabularySizeError as error:
                    print(f"{name}：{error}，跳过 BPE 合并，使用基础词表测量", flush=True)
            else:
                tokenizer.build_vocab(vocab_texts, min_freq=MIN_FREQ)
            if cache_path is not None:
                tokenizer.save(cache_path)
                print(f"{name} 已保存词表 {cache_path}", flush=True)

        if isinstance(tokenizer, BPETokenizer):
            print(f"{name} 实际词表大小 {tokenizer.vocab_size:,}", flush=True)
        print(f"正在测量 {name}", flush=True)
        results[name] = measure(tokenizer, test_texts)
    print(f"吞吐量计时重复 {REPEATS} 次，不计读取和建表时间")
    print()
    print("| " + " | ".join(["指标", *results]) + " |")
    print("| --- |" + " ---: |" * len(results))
    for metric in next(iter(results.values())):
        values = [result[metric] for result in results.values()]
        print("| " + " | ".join([metric, *values]) + " |")


if __name__ == "__main__":
    parser = ArgumentParser(description="比较字符级、字节级和字节级 BPE")
    cache_options = parser.add_mutually_exclusive_group()
    cache_options.add_argument(
        "--vocab-cache",
        type=Path,
        default=DEFAULT_VOCAB_CACHE,
        help="指定词表缓存目录，默认使用项目下的 .cache/tokenizers",
    )
    cache_options.add_argument("--no-vocab-cache", action="store_true", help="重新建表并直接测量")
    args = parser.parse_args()
    main(None if args.no_vocab_cache else args.vocab_cache)
