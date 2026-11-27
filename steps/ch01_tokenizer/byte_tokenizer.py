import json
import re
from pathlib import Path
from uuid import uuid4


DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    # 基础控制 Token
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    # ChatML 对话边界（SFT / 多轮对话）
    "<|im_start|>",
    "<|im_end|>",
    # 思考链与工具调用（Reasoning / Tool Calling / Agentic RL，对齐 MiniMind-3）
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    # 预留扩展槽位（不改变 Embedding 矩阵形状即可在后续阶段启用新标记）
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
)


class ByteTokenizer:
    """UTF-8 字节直接作为 Token ID，特殊 Token 从 256 开始。"""

    DEFAULT_SPECIAL_TOKENS = DEFAULT_SPECIAL_TOKENS

    def __init__(self, special_tokens: list[str] | None = None):
        # 定义特殊 Token, 几个基础特殊 Token 必须存在
        self.special_tokens = (
            list(DEFAULT_SPECIAL_TOKENS) if special_tokens is None else list(special_tokens)
        )
        assert "<pad>" in self.special_tokens
        assert "<bos>" in self.special_tokens
        assert "<eos>" in self.special_tokens
        assert "<unk>" in self.special_tokens
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("特殊 Token 不能重复")
        self._special_token_set = set(self.special_tokens)
        self._special_pattern = re.compile(
            "(" + "|".join(re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        )
        self.token_to_id: dict[int | bytes | str, int] = {}
        self.id_to_token: dict[int, int | bytes | str] = {}
        self._reset_byte_vocab()

    def _reset_byte_vocab(self) -> None:
        self.token_to_id.clear()
        self.id_to_token.clear()
        for byte in range(256):
            self.token_to_id[byte] = byte
            self.id_to_token[byte] = byte
        for idx, token in enumerate(self.special_tokens, start=256):
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    def build_vocab(self, texts: list[str], min_freq: int) -> None:
        """与字符级分词器共用建表接口，字节词表在初始化时已固定。"""
        self._reset_byte_vocab()

    def save(self, path: str | Path) -> None:
        """保存特殊 Token，基础字节的 ID 由字节值决定。"""
        data = {
            "kind": "byte",
            "special_tokens": self.special_tokens,
        }
        path = Path(path)
        temporary = path.with_name(f".{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> "ByteTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("kind") != "byte":
            raise ValueError(f"{path} 不是 byte 词表")
        special = data.get("special_tokens")
        if (
            not isinstance(special, list)
            or not all(isinstance(token, str) for token in special)
            or len(set(special)) != len(special)
            or not {"<pad>", "<unk>", "<bos>", "<eos>"}.issubset(special)
        ):
            raise ValueError(f"{path} 的特殊 Token 列表无效")
        return cls(special)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    def _encode_ordinary(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = False,
    ) -> list[int]:
        if allow_special and text:
            ids: list[int] = []
            for part in self._special_pattern.split(text):
                if not part:
                    continue
                if part in self._special_token_set:
                    ids.append(self.token_to_id[part])
                else:
                    ids.extend(self._encode_ordinary(part))
        else:
            ids = self._encode_ordinary(text)
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """将 token IDs 解码回文本，并保留特殊 token 的处理方式。"""
        try:
            raw = bytes(ids)
        except ValueError:
            # 特殊 Token 和 BPE 片段需要按原有的分段逻辑解码。
            pass
        else:
            return raw.decode("utf-8", errors="replace")

        special_ids = {self.token_to_id[tok] for tok in self.special_tokens}
        parts: list[str] = []
        byte_buffer = bytearray()

        def flush_bytes():
            if byte_buffer:
                parts.append(byte_buffer.decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for idx in ids:
            if idx in special_ids:
                flush_bytes()
                if not skip_special:
                    parts.append(self.id_to_token[idx])
                continue

            token = self.id_to_token[idx]
            if isinstance(token, int):
                byte_buffer.append(token)
            elif isinstance(token, bytes):
                byte_buffer.extend(token)
            else:
                # <unk> 等非字节 token 无法还原为原始字节。
                flush_bytes()
                parts.append(token)

        flush_bytes()
        return "".join(parts)


if __name__ == "__main__":
    tok = ByteTokenizer()
    print("词表大小:", tok.vocab_size)
    samples = [
        "你好，LLM!",
        "老虎是凶猛的动物。"
    ]
    for sample in samples:
        ids = tok.encode(sample, add_bos=True, add_eos=True)
        restored = tok.decode(ids, skip_special=False)
        print("原始文本:", sample)
        print("编码 ID:", ids)
        print("解码还原:", restored)
