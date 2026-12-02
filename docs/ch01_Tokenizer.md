# Tokenizer

## Tokenizer是什么？

模型本身是无法直接处理文本的。无论是早期的 TextCNN，还是现在的大语言模型，模型接收的都是一串串的数字。Tokenizer就是负责把文本切成一个个单位，再把它们转换成一串 数字（Token ID）的转换器。

早期的文本处理常常以词为单位。英文里的空格可以提供词边界，中文通常要借助分词工具（例如jieba分词），把一句话切成一个个词。以词为单位时，可以先扫描训练语料得到词表，然后用这份词表把新文本里的词转换为对应的 ID。

假设训练语料只有下面两行：
```text
你好，世界！
hello world!
```

把两行文本里的词和标点都编号，再为未知项留出 `<unk>`，就得到一份词表：
```json
{
    "你好": 0,
    "世界": 1,
    "hello": 2,
    "world": 3,
    "！": 4,
    "!": 5,
    "，": 6,
    "<unk>": 7
}
```

用这份词表编码两段新文本，看看结果：
```text
原文：世界，你好！
ids：[1, 6, 0, 4]

原文：hello，你好呀。
ids：[2, 6, 0, 7, 7]
```

第二段里的「呀」和句号`。`在词表里查不到，都只能用 `<unk>` 表示。这就是词表外（OOV，Out Of Vocabulary）问题。

实际应用时，词表的长度是有限的，而新词、拼写变化等一直会出现，所以按词切分时不可避免地会遇到大量的OOV问题。实际上目前的LLM，都采用了更基本更细粒度的元素作为切分单位。

![词级分词器（Word-Level Tokenizer）原理](./images/ch01_word_tokenizer.png)

## 基于字符的Tokenizer

按字符切分是一个很容易想到的切分方式。字符级 Tokenizer 每次取一个字符，比如词表里有「火」和「车」，即使训练语料里从没出现过「火车」，也能用这两个字符表示。用字符代替词，未见过的词仍有机会完整编码，只有组成它的字符也不在词表里时，才会用到 `<unk>`。

除了文本里的字符，词表通常还会留出专门的位置给控制标记（Special Tokens）。为了和后续预训练、SFT 对话微调、思考链与工具调用（对齐 MiniMind-3）无缝衔接，我们在词表开头统一预置 16 个特殊 Token：
```text
<pad>           补齐长度使用的占位符
<unk>           未知符号
<bos>           文本序列开始
<eos>           文本序列结束
<|im_start|>    ChatML 对话轮次 / 角色开始（SFT 阶段使用）
<|im_end|>      ChatML 对话轮次 / 角色结束（SFT 阶段使用）
<think>         思考链开始（Reasoning 阶段使用）
</think>        思考链结束
<tool_call>     工具调用开始（Tool Calling / Agent 阶段使用）
</tool_call>    工具调用结束
<tool_response> 工具返回结果开始
</tool_response> 工具返回结果结束
<|reserved_0|> ~ <|reserved_3|>  预留扩展槽位
```

之所以额外预留 4 个 `<|reserved_*|>` 槽位，是因为模型一旦开始预训练，`Embedding` 和输出头的词表维度就固定了。提前留好槽位，后续阶段需要新增控制标记时可以直接复用已有 ID，无需扩容词表或修改权重形状。

另外，在 `encode` 中默认关闭特殊 Token 解析（`allow_special=False`）：普通用户输入里即使出现字面量 `<|im_end|>`，也会按普通文本编码，避免触发控制语义（防特殊 Token 注入）；只有在构造对话模板或工具调用序列时，才显式传入 `allow_special=True`，将特殊标记原子化映射为单个 Token ID。

![字符级分词器（CharTokenizer）词表结构与编码流程](./images/ch01_char_tokenizer.png)

下面实现一个简单的字符级 Tokenizer。先统计语料中每个字符出现的次数，再给达到 `min_freq` 的字符编号。

```python
import re

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>", "<unk>", "<bos>", "<eos>",
    "<|im_start|>", "<|im_end|>",
    "<think>", "</think>",
    "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>",
    "<|reserved_0|>", "<|reserved_1|>", "<|reserved_2|>", "<|reserved_3|>",
)


class CharTokenizer:
    """基于字符的Tokenizer"""

    def __init__(self, special_tokens: list[str] | None = None):
        # 定义特殊Token，几个基础特殊Token必须存在
        self.special_tokens = (
            list(DEFAULT_SPECIAL_TOKENS) if special_tokens is None else list(special_tokens)
        )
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
        # 将特殊Token插入词表最前面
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
        # 高频字符先编号，同频时按字符排序，保证编号固定
        # lambda表达式中的-x[1]是字典值的负数，以实现降序排列；x[0]是键名。
        for ch, count in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
            if count >= min_freq and ch not in self.token_to_id:
                self.token_to_id[ch] = next_id
                self.id_to_token[next_id] = ch
                next_id += 1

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
        # 逐字符查表转换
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
            # 反向查表还原
            chars.append(self.id_to_token[idx])
        return "".join(chars)
```

拿四条小语料试一下。完整示例可以在 [char_tokenizer.py](../steps/ch01_tokenizer/char_tokenizer.py) 里运行。

```python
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
```

运行结果如下。

```text
词表大小: 142
原始文本: 你好，LLM!
编码 ID: [2, 1, 1, 31, 49, 49, 50, 1, 3]
解码还原: <bos><unk><unk>，LLM<unk><eos>
原始文本: 老虎是凶猛的动物。
编码 ID: [2, 124, 126, 39, 85, 116, 30, 53, 59, 42, 3]
解码还原: <bos>老虎是凶猛的动物。<eos>
```

第一句里的「你」「好」和 `!` 没出现在这四条训练文本里，所以编码后都成了 `<unk>`。原来的字符到这一步就丢失了。

## 基于字节的Tokenizer

考虑到文本本身在计算机中就是按字节储存的，一段文本转成 UTF-8 后，就是一串取值在 0 到 255 之间的字节序列。如果把这 256 个值都放进词表，即使遇到训练时没见过的汉字或 emoji，也能用它对应的几个字节来表示。而且ASCII 范围内的字母、数字和符号仍然只占一个字节。这种做法就是基于字节的Tokenizer。

这里让字节值直接等于 Token ID，16 个特殊 Token（与字符级相同，含基础控制、对话、思考链、工具调用和预留槽位）从 256 开始编号，基础词表共 272 项。普通文本编码时直接用 `list(text.encode("utf-8"))`，遇到 `allow_special=True` 时先按特殊 Token 切分再分别编码；解码时普通字节序列可以直接用 `bytes(ids)` 转回去，遇到特殊 Token 则先把前面累积的字节解码，再处理标记。

![字节级分词器（ByteTokenizer）UTF-8 编码与还原](./images/ch01_byte_tokenizer.png)

```python
class ByteTokenizer:
    """UTF-8 字节直接作为 Token ID，特殊 Token 从 256 开始。"""

    def __init__(self, special_tokens: list[str] | None = None):
        # 定义特殊 Token，与 CharTokenizer 保持同一套默认特殊词表
        self.special_tokens = (
            list(DEFAULT_SPECIAL_TOKENS) if special_tokens is None else list(special_tokens)
        )
        self._special_token_set = set(self.special_tokens)
        self._special_pattern = re.compile(
            "(" + "|".join(re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        )
        self.token_to_id: dict[int | bytes | str, int] = {}
        self.id_to_token: dict[int, int | bytes | str] = {}
        self._reset_byte_vocab()

    def _reset_byte_vocab(self) -> None:
        # 基于字节的词表无需读取文本，直接生成词表
        self.token_to_id.clear()
        self.id_to_token.clear()
        # 普通 Token 的 ID 就是字节值，特殊 Token 放在后面
        for byte in range(256):
            self.token_to_id[byte] = byte
            self.id_to_token[byte] = byte

        for idx, token in enumerate(self.special_tokens, start=256):
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    def build_vocab(self, texts: list[str], min_freq: int) -> None:
        """与字符级分词器共用建表接口，字节词表在初始化时已固定。"""
        self._reset_byte_vocab()

    def _encode_ordinary(self, text: str) -> list[int]:
        # 编码直接将 text 转为 UTF-8 字节序列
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
            ids.insert(0, self.token_to_id["<bos>"])
        if add_eos:
            ids.append(self.token_to_id["<eos>"])
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """将 token IDs 解码回文本，并保留特殊 token 的处理方式。"""
        try:
            raw = bytes(ids)
        except ValueError:
            # 特殊 Token 和 BPE 片段需要按原有的分段逻辑解码。
            pass
        else:
            # 一般情况直接解码就行了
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
```

拿前面的 `你好，LLM!` 再试一次。这个例子可以直接运行 [byte_tokenizer.py](../steps/ch01_tokenizer/byte_tokenizer.py) 看结果。

```text
词表大小: 272
原始文本: 你好，LLM!
编码 ID: [258, 228, 189, 160, 229, 165, 189, 239, 188, 140, 76, 76, 77, 33, 259]
解码还原: <bos>你好，LLM!<eos>
```

中间的 `228, 189, 160` 是「你」的三个 UTF-8 字节。`L` 只用一个字节，值是 76。去掉首尾的特殊 Token，这段文本一共有 7 个字符，字节级切分产生了 13 个 Token。字符级切分只需要 7 个位置，但刚才的字符词表缺了其中三项。字节级保留了原文，代价是同一段文本要占更多位置。

## 字符切分和字节切分怎么选？

把刚才的例子放大一点。我们从 `pretrain_t2t_mini.jsonl` 随机抽出 1% 的语料建表，再从剩下的语料中抽出占全量 0.2% 的文本做测量。实际抽到 12,702 条建表文本和 2,540 条测量文本。字符级词表收录训练语料里至少出现一次的字符，字节级词表直接覆盖全部 256 个字节。

| 指标                   | CharTokenizer | ByteTokenizer |
| -------------------- | ------------: | ------------: |
| 词表大小（含特殊 Token）      |         6,462 |           260 |
| 字符压缩率（字符数 / Token 数） |        1.000× |        0.398× |
| 字节压缩率（字节数 / Token 数） |        2.515× |        1.000× |
| 普通词表利用率              |        63.02% |        73.44% |
| 未知 Token 率           |         0.03% |         0.00% |
| 逐条完全还原率              |        94.92% |       100.00% |
| 编码吞吐量（输出 Token/s）    |     8,382,951 |   217,835,950 |
| 解码吞吐量（输入 Token/s）    |    14,551,913 |   140,943,199 |

字符级Tokenizer一个字符占一个位置，所以字符压缩率是 1.000×。字节压缩率2.5x表示每个 Token 平均对应2.5个原始 UTF-8 字节。纯字节级一个 Token 就是一个字节，所以字节压缩率是 1.000×。这批文本里，纯字节级Tokenizer产生的 Token 数约是字符级的 2.52 倍，Token表达文本的效率较低。

字符级Tokenizer也存在一个问题，即使未知 Token 率很低，仍可能影响不少文本。只要一条文本里有一个字符变成 `<unk>`，整条就无法完全还原。这次只有 0.03% 的 Token 未知，逐条还原率却是 94.92%。

字节级用更小的词表完整还原了全部测量文本，编解码也更快，但每多出来一个 Token，后面的模型就得多处理一个位置。

我们想保留字节的覆盖能力，又希望常见内容少占一些位置。既然「你」的三个 UTF-8 字节经常连在一起，能不能在词表里加一个新的 Token，遇到这几个字节就用它们的合并结果？

## 用 BPE 改进字节切分

BPE（Byte Pair Encoding）从原有字节词表出发，每一轮找出出现次数最多的相邻 Token 对，把它合成一个新 Token。旧 Token 仍留在词表里。常见片段可以用新 Token 表示，没学过的片段依然可以拆到底层字节。

先用两条很短的语料 `abab` 和 `ab` 手算一下。它们全是 ASCII，每个字符刚好是一个字节，方便直接用字母写出每轮的序列。

| 轮次    | 本轮选中的相邻对                | 第一条文本          | 第二条文本    |
| ----- | ----------------------- | -------------- | -------- |
| 初始    | 逐字节切分                   | `[a, b, a, b]` | `[a, b]` |
| 第 1 轮 | `(a, b)`，出现 3 次，使用x表示ab | `[x, x]`       | `[x]`    |
| 第 2 轮 | `(x, x)`，出现 1 次，使用y表示xx | `[y]`          | `[x]`    |

第一轮扫描token后，发现`a`和`b`经常一起出现，合并后使用`x`表示，两条文本表示为`[x, x]` 和`[x]`。第二轮扫描，发现`x`和`x`经常在一起出现，合并后采用`y`表示，原始的两条文本表示为`[y]` 和`[x]`。这样操作后，词表长度增加了2, 但是两条文本的token长度从6降低到2。

![BPE（Byte Pair Encoding）训练与编码全流程](./images/ch01_bpe_algorithm.png)

下面的 `SimpleBPETokenizer` 继承上一节的 `ByteTokenizer`，沿用它的基础词表和解码方法。从项目根目录启动 Python，就可以依次运行下面两段代码。

```python
from collections import Counter
from steps.ch01_tokenizer.byte_tokenizer import ByteTokenizer

class SimpleBPETokenizer(ByteTokenizer):
    def __init__(self, special_tokens=None):
        super().__init__(special_tokens)
        # 键是相邻的两个 ID，值是合并后的 ID。字典保留规则的学习顺序。
        self.merges: dict[tuple[int, int], int] = {}

    def _token_bytes(self, token_id: int) -> bytes:
        token = self.id_to_token[token_id]
        if isinstance(token, int):
            return bytes([token])  # 基础词表把单个字节存为整数
        assert isinstance(token, bytes)
        return token                # 先前合并出的片段已经是 bytes

    def _add_merge(self, pair: tuple[int, int]) -> int:
        left, right = pair
        # 新 ID 对应两个旧片段的完整字节串，解码时按这个 ID 就能取回原始字节。
        merged = self._token_bytes(left) + self._token_bytes(right)
        merged_id = len(self.id_to_token)
        self.id_to_token[merged_id] = merged
        self.token_to_id[merged] = merged_id
        self.merges[pair] = merged_id
        return merged_id

    @staticmethod
    def _merge_pair(ids: list[int], pair: tuple[int, int], merged_id: int) -> list[int]:
        result = []
        index = 0
        while index < len(ids):
            if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                result.append(merged_id)
                index += 2  # 两个位置都已用过，下一次从它们后面开始
            else:
                result.append(ids[index])
                index += 1
        return result

    def build_vocab(self, texts: list[str], min_freq: int = 1, *, target_vocab_size: int):
        if min_freq < 1:
            raise ValueError("min_freq 必须至少为 1")
        super().build_vocab(texts, min_freq)
        self.merges.clear()
        if target_vocab_size < self.vocab_size:
            raise ValueError("目标词表大小小于基础词表大小")
        # 从原始 UTF-8 字节开始训练，每条文本保留为一条独立序列。
        encode_bytes = super()._encode_ordinary
        sequences = [encode_bytes(text) for text in texts]

        while self.vocab_size < target_vocab_size:
            counts = Counter()
            for ids in sequences:
                # 错开一位配对，例如 [97, 98, 97] 贡献 (97, 98) 和 (98, 97) 各一次。
                counts.update(zip(ids, ids[1:]))
            if not counts:
                break

            # 频次越高，负值越小，min 就会选中它。同频时再按两个 ID 的字典序选。
            pair = min(counts, key=lambda pair: (-counts[pair], pair))
            if counts[pair] < min_freq:
                break
            merged_id = self._add_merge(pair)
            # 每条序列都应用本轮规则，下一轮就能统计包含新 ID 的相邻对。
            sequences = [self._merge_pair(ids, pair, merged_id) for ids in sequences]

    def _encode_ordinary(self, text: str) -> list[int]:
        ids = super()._encode_ordinary(text)
        # 后学的规则可能用到先前生成的 ID，例如先合出 ab，才能把两个 ab 合成 abab。
        for pair, merged_id in self.merges.items():
            ids = self._merge_pair(ids, pair, merged_id)
        return ids
```

`SimpleBPETokenizer` 只需重写 `_encode_ordinary`，就能直接复用 `ByteTokenizer.encode` 里的 `add_bos`、`add_eos` 和 `allow_special` 逻辑。

在上面的例子里，第一轮的 `_add_merge((97, 98))` 拼出 `b"ab"`，给它分配 ID 272（接在 256 个字节和 16 个特殊 Token 之后）。`_merge_pair` 随后从左到右扫描，把第一条文本的 `[97, 98, 97, 98]` 改写为 `[272, 272]`。注意命中后要前进两位。比如 `aaa` 里能数到两个相邻的 `(a, a)`，但它们共用中间的 `a`，所以这一轮只能合并左边的一对。

可以把 `target_vocab_size` 看成词表的预算。默认的基础词表占 272 项，每合并一轮，词表就多一个 Token。如果没有相邻对，或者最高频的相邻对也达不到 `min_freq`，训练就提前结束。

训练结束后，编码新文本时按学习顺序应用这些规则。比如编码 `ababab`，先得到 `[ab, ab, ab]`，再得到 `[abab, ab]`。这两个片段的 ID 分别是 273 和 272。解码时根据 ID 取出对应的字节，拼好后整体做 UTF-8 解码。一个合并 Token 可能只包含某个汉字的一部分，先拼字节才能正确还原。

```python
tokenizer = SimpleBPETokenizer()
tokenizer.build_vocab(["abab", "ab"], target_vocab_size=tokenizer.vocab_size + 2)
print(tokenizer.merges)       # {(97, 98): 272, (272, 272): 273}
ids = tokenizer.encode("ababab")
print(ids)                    # [273, 272]
print(tokenizer.decode(ids))  # ababab
```

要观察每一轮的频次和合并后的序列，可以运行项目中的 [simple_bpe_tokenizer.py](../steps/ch01_tokenizer/simple_bpe_tokenizer.py)。

```bash
uv run python steps/ch01_tokenizer/simple_bpe_tokenizer.py
```

## 预切分：不让合并跨过自然边界

直接把整段文本送进 BPE 有一个隐患：如果语料里经常出现 `猫。`、`cat.` 或 `2026年`，BPE 会把词尾与标点、中英文边界甚至数字和汉字合并进同一个 Token。这不仅会污染词表（`cat`、`cat.`、`cat,` 各自占一个槽位），还会让同一个词在不同上下文里切出完全不同的 ID。

工业级字节 BPE（如 GPT-4、LLaMA-3、Qwen）在合并之前都会增加一步**预切分（Pre-tokenization）**：先用正则表达式把文本拆成互不重叠的独立片段，再**在每个片段内部**独立统计和执行 BPE 合并，合并永远不会跨过片段边界。

项目里的优化版 [BPETokenizer](../steps/ch01_tokenizer/bpe_tokenizer.py) 使用纯标准库 `re` 实现了无损预切分正则：

```python
_HAN = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
DEFAULT_PRE_TOKENIZE_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"              # 英文常见缩写
    rf"|{_HAN}+"                          # 连续汉字（与拉丁字母隔离，不按固定字数硬截断）
    rf"| ?(?:(?!{_HAN})[^\W\d_]){{1,24}}" # 可选前导空格 + 非汉字字母（上限 24）
    r"| ?\d{1,3}"                         # 可选前导空格 + 1~3 位数字
    r"|[^\S\r\n]{1,16}(?!\S)"             # 连续水平空白（留出末尾 1 个空格给后续词吸附）
    r"|[^\S\r\n]{1,16}"                   # 独立水平空白（上限 16）
    r"|\r\n|\n|\r"                        # 换行符（\r\n 保持整体）
    r"|[\s\S]"                            # 兜底：标点、符号、Emoji 单字符切分，保证绝对无损
)
```

例如对 `"你好Hello，世界！ It's 2026年。"` 调用 `tok.pre_tokenize(...)`，会得到：

```text
['你好', 'Hello', '，', '世界', '！', ' It', "'s", ' 202', '6', '年', '。']
```

这样做同时带来两个额外收益：
1. 英文单词吸附前导空格（如 `' It'`），不需要为空格单独消耗大量 Token；中文、标点、数字各自隔离，不会跨界粘连。
2. 建表时可以把全语料切出的相同片段去重加权，大幅减少索引节点数；编码时每个片段更短，优先队列合并更快。如果希望与 `SimpleBPETokenizer` 做严格对照，也可以通过 `BPETokenizer(pattern=None)` 关闭预切分。

## 三种切分方式的实测对比

在刚才的样本上，把 BPE 分别放到两种规模下对比：一组是用 1% 语料（12,702 条）训出的 1,024 基线词表，另一组是混合预训练与 SFT 抽样语料、开启预切分训出的 6,400 词表（[bpe_6400.json](../model/bpe_6400.json)，对齐 MiniMind-3 词表规模）。继续使用同样的 2,540 条文本测量，可以直接看到词表与预切分带来的变化。

下表中的 BPE 数据使用项目中的 [优化版](../steps/ch01_tokenizer/bpe_tokenizer.py)。简单版建表时每轮都重新扫描语料，编码时逐条尝试合并规则，解码时逐个拼接字节片段，所以建表和编解码都更慢；当优化版设置 `pattern=None` 且与简单版共用同一份词表和合并规则时，两版编码得到的 Token ID 和解码还原的文本完全一致。

| 指标                   | CharTokenizer | ByteTokenizer | BPETokenizer (1,024) | BPETokenizer (6,400) |
| -------------------- | ------------: | ------------: | -------------------: | -------------------: |
| 词表大小（含特殊 Token）      |         6,474 |           272 |                1,024 |                6,400 |
| 字符压缩率（字符数 / Token 数） |        1.000× |        0.398× |               0.959× |               1.564× |
| 字节压缩率（字节数 / Token 数） |        2.515× |        1.000× |               2.413× |               3.935× |
| 普通词表利用率              |        63.02% |        73.44% |               93.14% |               97.74% |
| 未知 Token 率           |         0.03% |         0.00% |                0.00% |                0.00% |
| 逐条完全还原率              |        94.92% |       100.00% |              100.00% |              100.00% |
| 编码吞吐量（输出 Token/s）    |     8,254,975 |   160,081,385 |              944,316 |              270,317 |
| 解码吞吐量（输入 Token/s）    |    10,846,725 |   120,327,911 |           16,645,351 |           12,405,730 |

把四列放在一起看，结论非常清晰：

* **ByteTokenizer** 词表最小、编解码最快，也能 100% 还原原文，但同一段文本要拆成大量单字节 Token，序列过长会直接放大后续注意力层的计算和显存开销。
* **CharTokenizer** 把序列压到了每字 1 个 Token，但词表已经膨胀到 6,474，仍有 0.03% 的生僻字退化为 `<unk>`，导致逐条完全还原率跌到 94.92%。
* **BPETokenizer (1,024)** 只用 1,024 项词表就完成了折中：Token 数降到纯字节级的约 41%，同时保持 100% 无损还原。
* **BPETokenizer (6,400)** 则在效果上全面反超字符级：词表规模（6,400）反而比字符级（6,474）更小，但字符压缩率达到 **1.564×**（字节压缩率 **3.935×**），同一批文本所需 Token 数比字符级少约 **36%**、比纯字节级少约 **75%**，且普通词表利用率高达 **97.74%**、逐条还原率 **100.00%**。这个压缩率也正好落在 MiniMind 官方 6,400 词表（约 1.5~1.7 字符/Token）的区间内。

合并规则只需训练一次，每段新文本在编码时仍要应用规则。开启预切分与 6,400 词表后，纯 Python 编码吞吐降到约 27 万 Token/s（但因为产出 Token 更少，每秒仍可处理约 1MB 原文），解码依然维持在 1,240 万 Token/s 以上，完全满足本项目后续全流程实验需求；工业界在更大规模语料上通常用 Rust 实现相同算法（如 `tiktoken`、HuggingFace `tokenizers`）来进一步拉高吞吐。

### 词表训练脚本与复现

上面 6,400 词表由项目中的流式训练脚本 [train_bpe.py](../steps/ch01_tokenizer/train_bpe.py) 训练生成，将作为后续所有章节共用的基础词表。面对 GB 级 JSONL 文件，脚本与 `BPETokenizer` 做了几项内存与 I/O 优化：8MB 顺序流式读取、未抽中行跳过 `json.loads`、建完索引立即释放片段字典并无损回收低于 `min_freq` 的相邻对。

常用参数如下：
* `--input`：支持单个或多个 JSONL 文件，自动兼容 Pretrain（`text`）与 SFT（`conversations`）格式，默认混合 `pretrain_t2t_mini.jsonl` 与 `sft_t2t_mini.jsonl`。
* `--sample-rate`：按行均匀抽样比例（默认 `0.1`）；传 1 个值作用于全部文件，或按 `--input` 顺序逐文件指定以控制混合比例。
* `--vocab-size`：目标词表大小（默认 `6400`），`--min-freq` 控制最低合并频次（默认 `2`）。
* `--output-dir` / `--output`：指定输出目录（自动保存为 `bpe_<vocab_size>.json`）或完整文件路径；训练前会先打印各来源文件的抽样行数、文本占比与字节占比。

例如按约 80% 预训练 + 20% SFT 样本比例训练 6,400 词表并保存到 `model/` 目录：

```bash
uv run python steps/ch01_tokenizer/train_bpe.py \
  --input dataset/pretrain_t2t_mini.jsonl dataset/sft_t2t_mini.jsonl \
  --sample-rate 0.1 0.035 --vocab-size 6400 --output-dir model
```

如果要复现前文的横向评测，可以运行 [metric.py](../steps/ch01_tokenizer/metric.py)（它默认会缓存词表，用相同语料和参数再次评测时会直接加载）：

```bash
uv run python steps/ch01_tokenizer/metric.py
```

到这里，文本已经变成一串 Token ID，我们也拿到了一份可复用于全系列的 6,400 词表。下一章从这些 ID 出发，看看模型怎样用 Embedding 把它们变成可以参与计算的向量。
