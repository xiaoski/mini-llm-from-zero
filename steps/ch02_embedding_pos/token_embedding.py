"""第 2 章交付组件：Batch Padding 与基于 nn.Embedding 的 TokenEmbedding。"""

from pathlib import Path
import sys

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from steps.ch01_tokenizer.bpe_tokenizer import BPETokenizer


DEFAULT_VOCAB_PATH = PROJECT_ROOT / "model" / "bpe_6400.json"


def pad_batch(sequences: list[list[int]], pad_id: int) -> torch.Tensor:
    """将不等长 Token ID 序列右侧补齐为二维整数张量 (B, L)。"""
    if not sequences:
        raise ValueError("sequences 不能为空")
    max_len = max(len(seq) for seq in sequences)
    padded = [seq + [pad_id] * (max_len - len(seq)) for seq in sequences]
    return torch.tensor(padded, dtype=torch.long)  # (B, L)


class TokenEmbedding(nn.Module):
    """工程交付版词嵌入层：封装 PyTorch 官方 nn.Embedding，供后续章节接入。"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        pad_id: int | None = None,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self._init_weights(init_std)

    def _init_weights(self, init_std: float) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=init_std)
        if self.pad_id is not None:
            with torch.no_grad():
                self.embedding.weight[self.pad_id].zero_()

    @property
    def weight(self) -> nn.Parameter:
        return self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: (B, L) -> return: (B, L, D)"""
        return self.embedding(input_ids)


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    tok = BPETokenizer.load(DEFAULT_VOCAB_PATH)
    samples = ["老虎是凶猛的动物。", "你好，LLM!"]
    encoded = [tok.encode(text, add_bos=True, add_eos=True) for text in samples]
    input_ids = pad_batch(encoded, pad_id=tok.pad_id).to(device)  # (B=2, L=13)

    token_emb = TokenEmbedding(tok.vocab_size, d_model=512, pad_id=tok.pad_id).to(device)
    out = token_emb(input_ids)  # (B=2, L=13, D=512)

    print(f"设备: {device} | input_ids: {tuple(input_ids.shape)} -> embeddings: {tuple(out.shape)}")
    print(f"<pad> 位置最大绝对值: {out[input_ids == tok.pad_id].abs().max().item():.1f}")
