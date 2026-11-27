"""流式训练字节级 BPE 分词器，面向 GB 级 JSONL 语料优化内存与 I/O。

用法示例：
    # 默认配置：混合 pretrain_t2t_mini + sft_t2t_mini，抽样率 0.1，词表长度 6400
    uv run python steps/ch01_tokenizer/train_bpe.py

    # 按文件分别控制抽样比例（一一对应 --input）
    uv run python steps/ch01_tokenizer/train_bpe.py ^
        --input dataset/pretrain_t2t_mini.jsonl dataset/sft_t2t_mini.jsonl ^
        --sample-rate 0.1 0.05 --vocab-size 6400 ^
        --output-dir minillm/tokenizer
"""

from argparse import ArgumentParser
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from time import perf_counter

from tqdm import tqdm

if __package__:
    from .bpe_tokenizer import BPETokenizer
else:
    from bpe_tokenizer import BPETokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUTS = [
    PROJECT_ROOT / "dataset" / "pretrain_t2t_mini.jsonl",
    PROJECT_ROOT / "dataset" / "sft_t2t_mini.jsonl",
]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / ".cache" / "tokenizers"
DEFAULT_SAMPLE_RATE = 0.1
DEFAULT_VOCAB_SIZE = 6400
READ_BUFFER_BYTES = 8 * 1024 * 1024  # 8MB 顺序读缓冲，减少大文件磁盘系统调用


def _extract_texts(record: dict) -> Iterator[str]:
    """兼容 Pretrain（text）与 SFT（conversations）两种 JSONL 结构。"""
    text = record.get("text")
    if isinstance(text, str) and text:
        yield text
        return
    conversations = record.get("conversations")
    if isinstance(conversations, list):
        for turn in conversations:
            if isinstance(turn, dict):
                content = turn.get("content")
                if isinstance(content, str) and content:
                    yield content


def _resolve_sample_rates(paths: Sequence[Path], sample_rates: float | Sequence[float]) -> list[float]:
    if isinstance(sample_rates, (int, float)):
        rates = [float(sample_rates)] * len(paths)
    elif len(sample_rates) == 1:
        rates = [float(sample_rates[0])] * len(paths)
    elif len(sample_rates) == len(paths):
        rates = [float(rate) for rate in sample_rates]
    else:
        raise ValueError(
            f"--sample-rate 数量（{len(sample_rates)}）必须为 1，或与 --input 数量（{len(paths)}）一致"
        )
    for rate in rates:
        if not 0 < rate <= 1:
            raise ValueError(f"抽样率必须在 (0, 1] 之间，收到 {rate}")
    return rates


@dataclass
class FileSampleStats:
    path: Path
    rate: float
    total_lines: int = 0
    sampled_lines: int = 0
    text_count: int = 0
    byte_count: int = 0


def format_sample_stats(stats: Sequence[FileSampleStats]) -> str:
    total_lines = sum(item.total_lines for item in stats)
    total_sampled = sum(item.sampled_lines for item in stats)
    total_texts = sum(item.text_count for item in stats)
    total_bytes = sum(item.byte_count for item in stats)

    lines = [
        "",
        "语料抽样统计（即将进入索引构建与 BPE 合并）：",
        "| 来源文件 | 抽样率 | 总行数 | 抽样行数 | 文本条数 | 文本占比 | 字节量 (MB) | 字节占比 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in stats:
        text_ratio = item.text_count / total_texts if total_texts else 0.0
        byte_ratio = item.byte_count / total_bytes if total_bytes else 0.0
        lines.append(
            f"| {item.path.name} | {item.rate:g} | {item.total_lines:,} | {item.sampled_lines:,} | "
            f"{item.text_count:,} | {text_ratio:.2%} | {item.byte_count / (1024 * 1024):.2f} | {byte_ratio:.2%} |"
        )
    lines.append(
        f"| 合计 | - | {total_lines:,} | {total_sampled:,} | "
        f"{total_texts:,} | 100.00% | {total_bytes / (1024 * 1024):.2f} | 100.00% |"
    )
    lines.append("")
    return "\n".join(lines)


def stream_jsonl_texts(
    paths: Sequence[Path],
    *,
    sample_rates: float | Sequence[float] = 1.0,
    seed: int = 42,
    stats_out: list[FileSampleStats] | None = None,
    print_stats: bool = False,
) -> Iterator[str]:
    """单遍流式读取 JSONL 语料。

    大文件 I/O 优化：
    1. 使用 8MB 顺序读缓冲区，逐行流式 yield，内存保持 O(1)；
    2. 按文件对应的抽样率在全文件范围内均匀抽样，未抽中的行直接跳过，不执行 json.loads。
    """
    rates = _resolve_sample_rates(paths, sample_rates)
    rng = Random(seed)
    stats: list[FileSampleStats] = []
    for path, rate in zip(paths, rates):
        item = FileSampleStats(path=path, rate=rate)
        stats.append(item)
        with path.open("rb", buffering=READ_BUFFER_BYTES) as file:
            for raw_line in file:
                if not raw_line.strip():
                    continue
                item.total_lines += 1
                if rate < 1.0 and rng.random() >= rate:
                    continue

                record = json.loads(raw_line)
                if not isinstance(record, dict):
                    continue

                yielded_any = False
                for text in _extract_texts(record):
                    yield text
                    yielded_any = True
                    item.text_count += 1
                    item.byte_count += len(text.encode("utf-8"))
                if yielded_any:
                    item.sampled_lines += 1

    if stats_out is not None:
        stats_out.extend(stats)
    if print_stats:
        tqdm.write(format_sample_stats(stats))


def main() -> None:
    parser = ArgumentParser(description="流式训练字节级 BPE 分词器")
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=DEFAULT_INPUTS,
        help="一个或多个 JSONL 语料路径（默认混合 pretrain_t2t_mini 与 sft_t2t_mini）",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="词表输出目录（默认 .cache/tokenizers，自动保存为 bpe_<vocab_size>.json）",
    )
    output_group.add_argument(
        "--output",
        type=Path,
        default=None,
        help="指定完整的词表输出 JSON 文件路径（与 --output-dir 二选一）",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=DEFAULT_VOCAB_SIZE,
        help="目标词表大小（含基础字节与特殊 Token，默认 6400）",
    )
    parser.add_argument("--min-freq", type=int, default=2, help="最低合并频次")
    parser.add_argument(
        "--sample-rate",
        type=float,
        nargs="+",
        default=[DEFAULT_SAMPLE_RATE],
        help="按行均匀抽样比例 (0, 1]；传 1 个值作用于全部文件，或按 --input 顺序逐文件指定（默认 0.1）",
    )
    parser.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    parser.add_argument("--no-pre-tokenize", action="store_true", help="关闭正则预切分（用于对照实验）")
    args = parser.parse_args()

    missing = [str(p) for p in args.input if not p.exists()]
    if missing:
        raise FileNotFoundError(f"找不到语料文件: {', '.join(missing)}")

    rates = _resolve_sample_rates(args.input, args.sample_rate)
    pattern = None if args.no_pre_tokenize else BPETokenizer.DEFAULT_PATTERN
    tokenizer = BPETokenizer(pattern=pattern)

    inputs_desc = ", ".join(f"{path} (rate={rate})" for path, rate in zip(args.input, rates))
    print(f"输入语料: {inputs_desc}")
    print(
        f"训练配置: vocab_size={args.vocab_size:,}, min_freq={args.min_freq}, "
        f"pre_tokenize={pattern is not None}",
        flush=True,
    )

    start = perf_counter()
    text_stream = stream_jsonl_texts(
        args.input,
        sample_rates=rates,
        seed=args.seed,
        print_stats=True,
    )
    tokenizer.build_vocab(
        text_stream,
        min_freq=args.min_freq,
        target_vocab_size=args.vocab_size,
        show_progress=True,
    )
    elapsed = perf_counter() - start

    output_path = args.output if args.output is not None else args.output_dir / f"bpe_{args.vocab_size}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_path)
    print(f"\n训练完成：耗时 {elapsed:.2f}s，最终词表大小 {tokenizer.vocab_size:,}，已保存至 {output_path}")

    # 快速自检：普通文本 + ChatML/思考链特殊 Token 编解码还原
    demo_plain = "你好Hello，世界！ It's 2026年。"
    plain_ids = tokenizer.encode(demo_plain)
    assert tokenizer.decode(plain_ids) == demo_plain
    print(f"自检(普通文本): {demo_plain!r} -> {len(plain_ids)} tokens")

    demo_chat = "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>思考</think>你好！<|im_end|>"
    chat_ids = tokenizer.encode(demo_chat, allow_special=True)
    assert tokenizer.decode(chat_ids, skip_special=False) == demo_chat
    print(f"自检(对话模板): {len(chat_ids)} tokens，特殊 Token 还原通过")


if __name__ == "__main__":
    main()
