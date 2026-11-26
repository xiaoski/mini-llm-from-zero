"""教学版字节级 BPE。适合用几条短文本观察每一步合并。"""

import json
from collections import Counter
from pathlib import Path
from uuid import uuid4

if __package__:
    from .byte_tokenizer import ByteTokenizer
else:
    from byte_tokenizer import ByteTokenizer


class SimpleBPETokenizer(ByteTokenizer):
    """逐轮重算相邻对的频次，每条输入文本是一条独立序列。"""

    def __init__(self, special_tokens: list[str] | None = None):
        super().__init__(special_tokens)
        # 字典保留插入顺序，也就是合并规则的学习顺序。
        self.merges: dict[tuple[int, int], int] = {}

    @staticmethod
    def _merge_pair(ids: list[int], pair: tuple[int, int], merged_id: int) -> list[int]:
        """从左到右替换互不重叠的匹配。"""
        result: list[int] = []
        index = 0
        while index < len(ids):
            if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                result.append(merged_id)
                index += 2
            else:
                result.append(ids[index])
                index += 1
        return result

    def _token_bytes(self, token_id: int) -> bytes:
        token = self.id_to_token[token_id]
        if isinstance(token, int):
            return bytes([token])
        assert isinstance(token, bytes)
        return token

    def _add_merge(self, pair: tuple[int, int]) -> int:
        left, right = pair
        merged = self._token_bytes(left) + self._token_bytes(right)
        merged_id = len(self.id_to_token)
        self.token_to_id[merged] = merged_id
        self.id_to_token[merged_id] = merged
        self.merges[pair] = merged_id
        return merged_id

    def save(self, path: str | Path) -> None:
        data = {
            "kind": "byte_bpe",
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
    def load(cls, path: str | Path) -> "SimpleBPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("kind") != "byte_bpe":
            raise ValueError(f"{path} 不是 byte_bpe 词表")

        vocab = [
            bytes.fromhex(token["bytes"]) if isinstance(token, dict) else token
            for token in data["vocab"]
        ]
        tokenizer = cls([token for token in vocab if isinstance(token, str)])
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
        return tokenizer

    def build_vocab(
        self,
        texts: list[str],
        min_freq: int = 1,
        *,
        target_vocab_size: int,
        show_steps: bool = False,
    ) -> None:
        """训练到目标词表大小，或在没有足够频繁的相邻对时停止。"""
        if min_freq < 1:
            raise ValueError("min_freq 必须至少为 1")

        # 1. 从完整的 256 字节词表出发，每条文本单独转成字节 ID。
        super().build_vocab(texts, min_freq)
        self.merges.clear()
        if target_vocab_size < self.vocab_size:
            raise ValueError(f"目标词表大小 {target_vocab_size} 小于基础词表大小 {self.vocab_size}")
        encode_bytes = super().encode
        sequences = [encode_bytes(text) for text in texts]
        if show_steps:
            print("初始序列", [[self._token_bytes(idx) for idx in ids] for ids in sequences])

        while self.vocab_size < target_vocab_size:
            # 2. 每轮从头统计。aaa 中的 (a, a) 有两个相邻位置。
            counts: Counter[tuple[int, int]] = Counter()
            for ids in sequences:
                for pair in zip(ids, ids[1:]):
                    counts[pair] += 1
            if not counts:
                break

            # 3. 选择最高频的对。同频时选 ID 较小的一对，保证结果固定。
            pair = min(counts, key=lambda pair: (-counts[pair], pair))
            if counts[pair] < min_freq:
                break
            merged_id = self._add_merge(pair)

            # 4. 用同一条规则处理全部序列。合并后的序列进入下一轮。
            sequences = [self._merge_pair(ids, pair, merged_id) for ids in sequences]
            if show_steps:
                left, right = (self._token_bytes(idx) for idx in pair)
                merged = self._token_bytes(merged_id)
                readable_counts = {
                    (self._token_bytes(a), self._token_bytes(b)): count
                    for (a, b), count in counts.items()
                }
                print(f"第 {len(self.merges)} 轮相邻对频次", readable_counts)
                print(f"合并 {left!r} + {right!r} → {merged!r}（ID {merged_id}）")
                print("合并后序列", [[self._token_bytes(idx) for idx in ids] for ids in sequences])

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = super().encode(text)
        # 编码新文本时按学习顺序应用规则。
        for pair, merged_id in self.merges.items():
            ids = self._merge_pair(ids, pair, merged_id)
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids


if __name__ == "__main__":
    tokenizer = SimpleBPETokenizer()
    tokenizer.build_vocab(["abab", "ab"], target_vocab_size=tokenizer.vocab_size + 2, show_steps=True)

    sample = "ababab"
    ids = tokenizer.encode(sample)
    print(f"编码 {sample!r} → {ids}")
    print(f"解码 {ids} → {tokenizer.decode(ids)!r}")
