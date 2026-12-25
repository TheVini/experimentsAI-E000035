import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def ste(w, q):
    """Straight-through estimator: forward uses q, backward passes the gradient to the latent weight w."""
    return w + (q - w).detach()


def quant_absmean(w):
    """BitNet b1.58 absmean quantization: scale = mean|w| (per matrix), weights rounded to {-1, 0, +1} * scale."""
    g = w.abs().mean().clamp_min(1e-5)
    return g * torch.clamp(torch.round(w / g), -1, 1)


class QLinear(nn.Linear):
    """Linear layer without bias; with ternary=True the forward pass uses the absmean-ternarised weight (latent weight kept in fp32)."""

    def __init__(self, d_in, d_out, ternary=False):
        super().__init__(d_in, d_out, bias=False)
        self.ternary = ternary

    def forward(self, x):
        w = ste(self.weight, quant_absmean(self.weight.float()).to(self.weight.dtype)) if self.ternary else self.weight
        return F.linear(x, w.to(x.dtype) if x.dtype != w.dtype else w)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


def make_norm(norm, d):
    return nn.LayerNorm(d) if norm == "ln" else RMSNorm(d) if norm == "rms" else nn.Identity()


class Block(nn.Module):
    def __init__(self, d, heads, drop, ternary=False, norm="ln", layers=4):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = make_norm(norm, d), make_norm(norm, d)
        self.g = 1.0 / math.sqrt(2 * layers) if norm == "scaled_res" else 1.0   # fixed residual scale, no normalization
        self.qkv = QLinear(d, 3 * d, ternary)
        self.proj = QLinear(d, d, ternary)
        self.fc = QLinear(d, 4 * d, ternary)
        self.out = QLinear(4 * d, d, ternary)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = x + self.g * self.drop(self.proj(a))
        return x + self.g * self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))


class GPT(nn.Module):
    """4 layers, d = 128, 4 heads, context 128, character vocabulary; ~0.84M parameters. ternary=True: the 16 hidden weight matrices (qkv, proj, fc, out of each block) are absmean-ternary; embeddings, LayerNorm and lm_head stay in full precision."""

    def __init__(self, vocab, d=128, layers=4, heads=4, ctx=128, drop=0.1, ternary=False, norm="ln"):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop, ternary, norm, layers) for _ in range(layers))
        self.lnf = make_norm(norm, d)
        self.head = nn.Linear(d, vocab, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))
