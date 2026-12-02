"""GlassGPT — strictly <= 20K params: d=24, 2 layers, 2 heads, ctx=96, tied embeddings."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)
        self.act = nn.GELU()

    def forward(self, x, return_attn=False):
        B, T, D = x.shape
        y = self.ln1(x)
        qkv = self.qkv(y)
        q, k, v = qkv.chunk(3, dim=-1)
        hd = D // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        if return_attn:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            att = att.masked_fill(mask, float("-inf"))
            att = F.softmax(att, dim=-1)
            a = att @ v
        else:
            att = None
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a)
        x = x + self.fc2(self.act(self.fc1(self.ln2(x))))
        return (x, att) if return_attn else x


class GlassGPT(nn.Module):
    def __init__(self, vocab_size, d=24, n_layer=2, n_head=2, ctx=96):
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.n_layer = n_layer
        self.n_head = n_head
        self.ctx = ctx
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        # TIED: head weight == tok weight (no separate head parameters)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, return_attn=False):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos).unsqueeze(0)
        atts = [] if return_attn else None
        for blk in self.blocks:
            if return_attn:
                x, a = blk(x, return_attn=True)
                atts.append(a)
            else:
                x = blk(x)
        x = self.ln_f(x)
        logits = x @ self.tok.weight.T          # tied embedding
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
            return (logits, loss) if not return_attn else (logits, loss, atts)
        return logits if not return_attn else (logits, atts)
