"""第 2 章（教学演示，独立于交付物）：极简手写词嵌入，突出“查表矩阵”本质。"""

from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from steps.ch01_tokenizer.bpe_tokenizer import BPETokenizer

DEFAULT_VOCAB_PATH = PROJECT_ROOT / "model" / "bpe_6400.json"


class ManualTokenEmbedding(nn.Module):
    """极简教学版词嵌入：只有一张 (V, D) 可学习矩阵，前向就是按 ID 取行。"""

    def __init__(self, vocab_size: int, d_model: int, init_std: float = 0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, d_model) * init_std)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # (B, L) -> (B, L, D)
        return self.weight[input_ids]


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = BPETokenizer.load(DEFAULT_VOCAB_PATH)
    ids = torch.tensor([tok.encode("你好，LLM!", add_bos=True, add_eos=True)], device=device)  # (B=1, L=8)

    emb = ManualTokenEmbedding(vocab_size=tok.vocab_size, d_model=512).to(device)

    out_lookup = emb(ids)                                                             # (1, 8, 512)
    out_matmul = F.one_hot(ids, num_classes=tok.vocab_size).float() @ emb.weight      # (1, 8, 6400) @ (6400, 512)

    print(f"设备: {device} | 输入形状 (B, L)={tuple(ids.shape)} -> 输出形状 (B, L, D)={tuple(out_lookup.shape)}")
    print(f"查表 vs One-Hot 矩阵乘最大误差: {(out_lookup - out_matmul).abs().max().item():.2e}")
    assert torch.allclose(out_lookup, out_matmul, atol=1e-6)
