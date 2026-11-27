import json
import re
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable
from heapq import heapify, heappop, heappush
from itertools import repeat
from pathlib import Path
from uuid import uuid4

from tqdm import tqdm

if __package__:
    from .byte_tokenizer import ByteTokenizer
else:
    from byte_tokenizer import ByteTokenizer


_SINGLE_BYTE_PIECES = {byte: bytes([byte]) for byte in range(256)}

_HAN = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"

# 纯标准库 re 实现的无损预切分正则（自包含，无需 re.DOTALL）：
# 1. 英文常见缩写 ('s/'t/'re 等)
# 2. 连续汉字（与拉丁字母隔离，避免中英粘连，不按固定字数硬截断词）
# 3. 可选前导空格 + 非汉字字母（上限 24，防止超长异常串拖慢合并）
# 4. 可选前导空格 + 1~3 位数字（避免长数字污染词表）
# 5. 连续水平空白（保留末尾 1 个空格给后续词吸附，上限 16）
# 6. 独立水平空白（上限 16）
# 7. 换行符（\r\n 保持整体）
# 8. 兜底：标点、符号、Emoji 单字符切分，保证绝对无损
DEFAULT_PRE_TOKENIZE_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"
    rf"|{_HAN}+"
    rf"| ?(?:(?!{_HAN})[^\W\d_]){{1,24}}"
    r"| ?\d{1,3}"
    r"|[^\S\r\n]{1,16}(?!\S)"
    r"|[^\S\r\n]{1,16}"
    r"|\r\n|\n|\r"
    r"|[\s\S]"
)


class VocabularySizeError(ValueError):
    """目标词表容不下基础 Token。"""


class BPETokenizer(ByteTokenizer):
    """在完整的 256 字节词表上训练 BPE，默认先做正则预切分，合并不会跨片段边界。"""

    DEFAULT_PATTERN = DEFAULT_PRE_TOKENIZE_PATTERN

    def __init__(
        self,
        special_tokens: list[str] | None = None,
        pattern: str | None = DEFAULT_PRE_TOKENIZE_PATTERN,
    ):
        super().__init__(special_tokens)
        if pattern == "":
            raise ValueError("预切分正则 pattern 不能为空字符串，如需关闭预切分请传 None")
        self.pattern = pattern
        self._compiled_pattern = re.compile(pattern) if pattern is not None else None
        self.merges: dict[tuple[int, int], int] = {}
        self._pairs_by_rank: dict[int, tuple[int, int]] = {}
        self._decode_pieces = _SINGLE_BYTE_PIECES.copy()

    def pre_tokenize(self, text: str) -> list[str]:
        """按正则把文本切成独立片段；关闭预切分时整段文本作为一个片段。"""
        if not text:
            return []
        if self._compiled_pattern is None:
            return [text]
        if self._compiled_pattern.groups:
            return [match.group(0) for match in self._compiled_pattern.finditer(text)]
        return self._compiled_pattern.findall(text)

    def _add_merge(self, pair: tuple[int, int]) -> int:
        token_id = len(self.id_to_token)
        left_id, right_id = pair
        token = self._decode_pieces[left_id] + self._decode_pieces[right_id]
        self.token_to_id[token] = token_id
        self.id_to_token[token_id] = token
        self._decode_pieces[token_id] = token
        self.merges[pair] = token_id
        self._pairs_by_rank[token_id] = pair
        return token_id

    def save(self, path: str | Path) -> None:
        data = {
            "kind": "byte_bpe",
            "pattern": self.pattern,
            "vocab": [
                {"bytes": token.hex()} if isinstance(token, bytes) else token
                for token in self.id_to_token.values()
            ],
            "merges": [[left, right, token_id] for (left, right), token_id in self.merges.items()],
        }
        path = Path(path)
        temporary = path.with_name(f".{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("kind") != "byte_bpe":
            raise ValueError(f"{path} 不是 byte_bpe 词表")
        pattern = data.get("pattern")
        if pattern is not None and (not isinstance(pattern, str) or not pattern):
            raise ValueError(f"{path} 的预切分正则无效")

        vocab = [
            bytes.fromhex(token["bytes"]) if isinstance(token, dict) else token
            for token in data["vocab"]
        ]
        tokenizer = cls([token for token in vocab if isinstance(token, str)], pattern=pattern)
        base_size = tokenizer.vocab_size
        merged_tokens = vocab[base_size:]
        merges = {(left, right): token_id for left, right, token_id in data["merges"]}
        if (
            vocab[:base_size] != list(tokenizer.id_to_token.values())
            or not all(isinstance(token, bytes) for token in merged_tokens)
            or list(merges.values()) != list(range(base_size, len(vocab)))
            or any(
                type(part) is not int or not 0 <= part < token_id or 256 <= part < base_size
                for pair, token_id in merges.items()
                for part in pair
            )
        ):
            raise ValueError(f"{path} 的词表和合并规则不匹配")

        tokenizer.id_to_token = dict(enumerate(vocab))
        tokenizer.token_to_id = {token: idx for idx, token in enumerate(vocab)}
        tokenizer.merges = merges
        tokenizer._pairs_by_rank = {token_id: pair for pair, token_id in merges.items()}
        tokenizer._decode_pieces.update(enumerate(merged_tokens, start=base_size))
        return tokenizer

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def build_vocab(
        self,
        texts: Iterable[str],
        min_freq: int = 2,
        *,
        target_vocab_size: int,
        show_progress: bool = False,
    ):
        """按目标词表大小建表，计入基础和特殊 Token；支持流式可迭代对象输入。"""
        if min_freq < 1:
            raise ValueError("min_freq 必须至少为 1")
        self._reset_byte_vocab()
        self.merges.clear()
        self._pairs_by_rank.clear()
        self._decode_pieces = _SINGLE_BYTE_PIECES.copy()
        if target_vocab_size < self.vocab_size:
            raise VocabularySizeError(
                f"目标词表大小 {target_vocab_size} 小于基础词表大小 {self.vocab_size}"
            )
        if target_vocab_size == self.vocab_size:
            return

        # 流式读取文本并直接累加预切分片段频次，避免把整份语料常驻内存。
        chunk_counts: Counter[str] = Counter()
        rows = tqdm(texts, desc="BPE 预切分", unit="条", disable=not show_progress)
        for text in rows:
            for chunk in self.pre_tokenize(text):
                chunk_counts[chunk] += 1

        # 用紧凑数组保存 Token 和前后链接。每个片段两端的链接都是 -1。
        tokens = array("I")
        previous = array("i")
        following = array("i")
        weights_by_position = array("I")
        counts: dict[tuple[int, int], int] = defaultdict(int)
        locations: dict[tuple[int, int], array] = defaultdict(lambda: array("I"))
        base_encode = super()._encode_ordinary

        chunks = tqdm(chunk_counts.items(), desc="BPE 构建索引", unit="片段", disable=not show_progress)
        for chunk, weight in chunks:
            ids = base_encode(chunk)
            if len(ids) < 2:
                continue
            start = len(tokens)
            end = start + len(ids)
            tokens.extend(ids)
            previous.append(-1)
            previous.extend(range(start, end - 1))
            following.extend(range(start + 1, end))
            following.append(-1)
            weights_by_position.extend(repeat(weight, len(ids)))
            for position, pair in enumerate(zip(ids, ids[1:]), start):
                counts[pair] += weight
                locations[pair].append(position)

        # 索引构建完毕后立即释放片段字典，避免与倒排索引同时占用内存。
        chunk_counts.clear()

        # 已有相邻对的频次在后续合并中只减不增，低于 min_freq 的条目可立即无损回收。
        counts = {pair: count for pair, count in counts.items() if count >= min_freq}
        for pair in [pair for pair in locations if pair not in counts]:
            locations.pop(pair, None)

        # 负频次构造最大堆，同频时按 Token ID 排序。
        queue = [(-count, pair) for pair, count in counts.items()]
        heapify(queue)
        with tqdm(
            total=target_vocab_size - self.vocab_size,
            desc="BPE 合并", unit="次", disable=not show_progress,
        ) as progress:
            while queue and self.vocab_size < target_vocab_size:
                neg_count, pair = heappop(queue)
                if counts.get(pair, 0) != -neg_count:
                    continue

                left_id, right_id = pair
                merged_id = self._add_merge(pair)

                positions = locations.pop(pair)
                # 只有 (A, A) 会重叠，按从左到右的顺序解决重叠。
                ordered_positions = sorted(positions) if left_id == right_id else positions
                deltas: dict[tuple[int, int], int] = defaultdict(int)
                for position in ordered_positions:
                    right_pos = following[position]
                    # 索引只追加新位置，取出时跳过已被其他合并改变的旧边。
                    if right_pos < 0 or tokens[position] != left_id or tokens[right_pos] != right_id:
                        continue

                    before = previous[position]
                    after = following[right_pos]
                    weight = weights_by_position[position]
                    deltas[pair] -= weight
                    if before >= 0:
                        before_id = tokens[before]
                        deltas[before_id, left_id] -= weight
                        new_pair = (before_id, merged_id)
                        deltas[new_pair] += weight
                        locations[new_pair].append(before)
                    if after >= 0:
                        after_id = tokens[after]
                        deltas[right_id, after_id] -= weight
                        new_pair = (merged_id, after_id)
                        deltas[new_pair] += weight
                        locations[new_pair].append(position)
                        previous[after] = position

                    tokens[position] = merged_id
                    following[position] = after
                    following[right_pos] = -1

                for changed, delta in deltas.items():
                    count = counts.get(changed, 0) + delta
                    if count >= min_freq:
                        counts[changed] = count
                        if delta:
                            heappush(queue, (-count, changed))
                    else:
                        counts.pop(changed, None)
                        locations.pop(changed, None)
                progress.update(1)

        if show_progress and self.vocab_size < target_vocab_size:
            tqdm.write(f"BPE 提前结束，词表 {self.vocab_size:,}/{target_vocab_size:,}，无满足最低频次的相邻对")

    def _encode_ordinary(self, text: str) -> list[int]:
        base_encode = super()._encode_ordinary
        if not self.merges:
            return base_encode(text)
        if self._compiled_pattern is None:
            ids = base_encode(text)
            return self._encode_merges(ids) if len(ids) > 1 else ids
        ids: list[int] = []
        for chunk in self.pre_tokenize(text):
            chunk_ids = base_encode(chunk)
            if len(chunk_ids) > 1:
                chunk_ids = self._encode_merges(chunk_ids)
            ids.extend(chunk_ids)
        return ids

    def _encode_merges(self, ids: list[int]) -> list[int]:
        size = len(ids)
        lookup = self.merges.get
        positions_by_rank: dict[int, list[int]] = defaultdict(list)
        for position, pair in enumerate(zip(ids, ids[1:])):
            rank = lookup(pair)
            if rank is not None:
                positions_by_rank[rank].append(position)
        if not positions_by_rank:
            return ids

        queue = list(positions_by_rank)
        heapify(queue)
        previous = list(range(-1, size - 1))
        following = list(range(1, size + 1))

        def enqueue(rank: int, position: int) -> None:
            if rank not in positions_by_rank:
                heappush(queue, rank)
            positions_by_rank[rank].append(position)

        while queue:
            # 堆按规则排优先级，同一规则的所有候选在一个桶里。
            merged_id = heappop(queue)
            left_id, right_id = self._pairs_by_rank[merged_id]
            positions = positions_by_rank.pop(merged_id)
            if left_id == right_id:
                # (A, A) 的候选可能重叠，由最左位置优先合并。
                positions.sort()
            for left in positions:
                right = following[left]
                if not 0 <= right < size or ids[left] != left_id or ids[right] != right_id:
                    continue
                ids[left] = merged_id
                successor = following[right]
                following[left] = successor
                following[right] = -1
                # 新产生的相邻对含有新 Token，只可能属于更晚学到的规则。
                if successor < size:
                    previous[successor] = left
                    rank = lookup((merged_id, ids[successor]))
                    if rank is not None:
                        enqueue(rank, left)
                predecessor = previous[left]
                if predecessor >= 0:
                    rank = lookup((ids[predecessor], merged_id))
                    if rank is not None:
                        enqueue(rank, predecessor)

        result = []
        index = 0
        while index < size:
            result.append(ids[index])
            index = following[index]
        return result

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        if not self.merges:
            return super().decode(ids, skip_special)
        try:
            raw = b"".join(map(self._decode_pieces.__getitem__, ids))
        except KeyError:
            # 特殊 Token 交给基础分词器处理，包括 UTF-8 分段的行为。
            return super().decode(ids, skip_special)
        return raw.decode("utf-8", errors="replace")


if __name__ == "__main__":
    texts = [
        "猫科动物中最凶猛的应该是老虎。它们是世界上最大的猫科动物，可以长达3米，重达680千克，拥有锐利的爪子和牙齿，是非常强大的捕食者。",
        "Python is a programming language that lets you work quickly and integrate systems more effectively.",
        "预训练语料是大语言模型训练的基础，涵盖大规模、多来源、高质量的文本数据，通过清洗、去重、分词和数据调度处理后用于模型学习语言结构与语义。",
        "Machine Learning (ML) is a subset of Artificial Intelligence (AI) that enables systems to learn patterns from data and make predictions or decisions without explicit programming."
    ]
    tok = BPETokenizer()
    tok.build_vocab(texts, min_freq=1, target_vocab_size=300)
    print("词表大小:", tok.vocab_size)
    samples = [
        "你好，LLM!",
        "老虎是凶猛的动物。"
    ]
    for sample in samples:
        chunks = tok.pre_tokenize(sample)
        ids = tok.encode(sample, add_bos=True, add_eos=True)
        restored = tok.decode(ids, skip_special=False)
        print("原始文本:", sample)
        print("预切分结果:", chunks)
        print("编码 ID:", ids)
        print("解码还原:", restored)
