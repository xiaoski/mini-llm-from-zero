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


class CharTokenizer:
    """基于字符的Tokenizer"""

    DEFAULT_SPECIAL_TOKENS = DEFAULT_SPECIAL_TOKENS

    def __init__(self, special_tokens: list[str] | None = None):
        # 定义特殊Token, 几个基础特殊Token必须存在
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
        # Token id和文本的双向映射
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        # 初始化特殊词表
        self._init_special_tokens()

    def _init_special_tokens(self):
        # 将特殊Token插入词表最前面，一般建议使用0表示<pad>
        for idx, tok in enumerate(self.special_tokens):
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok

    def build_vocab(self, texts: list[str], min_freq):
        # 最简单的方式扫描语料，统计每一个字符出现的频率
        freq: dict[str, int] = {}
        for text in texts:
            for ch in text:
                freq[ch] = freq.get(ch, 0) + 1

        # 接着特殊token编号一般字符
        next_id = len(self.token_to_id)
        # 按频率倒序编号，这里的排序lambda，第一顺序是频数的负数(-x[1])实现按频率倒序，第二顺序是字符本身(x[0])的顺序，以确保词表中同频率词的顺序固定
        for ch, count in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
            if count >= min_freq and ch not in self.token_to_id:
                self.token_to_id[ch] = next_id
                self.id_to_token[next_id] = ch
                next_id += 1

    def save(self, path: str | Path) -> None:
        """按 Token ID 顺序保存字符词表。"""
        data = {
            "kind": "char",
            "special_tokens": self.special_tokens,
            "tokens": [self.id_to_token[idx] for idx in range(self.vocab_size)],
        }
        path = Path(path)
        temporary = path.with_name(f".{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("kind") != "char":
            raise ValueError(f"{path} 不是 char 词表")
        special = data.get("special_tokens")
        if (
            not isinstance(special, list)
            or not all(isinstance(token, str) for token in special)
            or len(set(special)) != len(special)
            or not {"<pad>", "<unk>", "<bos>", "<eos>"}.issubset(special)
        ):
            raise ValueError(f"{path} 的特殊 Token 列表无效")
        tokens = data.get("tokens")
        if (
            not isinstance(tokens, list)
            or tokens[:len(special)] != special
            or not all(isinstance(token, str) and len(token) == 1 for token in tokens[len(special):])
            or len(set(tokens)) != len(tokens)
        ):
            raise ValueError(f"{path} 的字符词表无效")
        tokenizer = cls(special)
        tokenizer.id_to_token = dict(enumerate(tokens))
        tokenizer.token_to_id = {token: idx for idx, token in enumerate(tokens)}
        return tokenizer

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
        return [self.token_to_id.get(ch, self.unk_id) for ch in text]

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
        special_ids = {self.token_to_id[t] for t in self.special_tokens}
        chars: list[str] = []
        for idx in ids:
            if skip_special and idx in special_ids:
                continue
            chars.append(self.id_to_token[idx])
        return "".join(chars)


if __name__ == "__main__":
    texts = [
        "猫科动物中最凶猛的应该是老虎。它们是世界上最大的猫科动物，可以长达3米，重达680千克，拥有锐利的爪子和牙齿，是非常强大的捕食者。",
        "Python is a programming language that lets you work quickly and integrate systems more effectively.",
        "预训练语料是大语言模型训练的基础，涵盖大规模、多来源、高质量的文本数据，通过清洗、去重、分词和数据调度处理后用于模型学习语言结构与语义。",
        "Machine Learning (ML) is a subset of Artificial Intelligence (AI) that enables systems to learn patterns from data and make predictions or decisions without explicit programming."
    ]
    tok = CharTokenizer()
    tok.build_vocab(texts, min_freq=1)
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

