"""The GenTF network, its training loop and its scoring loop (PyTorch). Imported only by `models/gentf.py`.

The output layer is one weight block per token slot, padded to the largest slot vocabulary, because the slot being
predicted is always known. That is an order of magnitude less work than a softmax over the whole vocabulary.
"""
from __future__ import annotations

import contextlib
import logging
import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

log = logging.getLogger("kaggle_agent.neural")

WARMUP = 0.05                 # share of the steps spent warming up
START_DIV = 25.0              # the first step uses lr / START_DIV
EMBED_STD = 0.2               # GPT-2's 0.02 is too quiet here: interactions of the label with two columns stall
MASKED = -1e4                 # logit of a code the slot never takes; finite, so no NaN can appear
SCORE_TOKENS = 2 ** 18        # tokens per scoring batch and label


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, ff_mult * d), nn.Linear(ff_mult * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        p = self.p if self.training else 0.0                  # SDPA applies dropout_p even in eval mode
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(b, t, d)), p, self.training)
        h = F.dropout(F.gelu(self.up(self.norm2(x))), p, self.training)
        return x + F.dropout(self.down(h), p, self.training)


class GenTF(nn.Module):
    """P(next token | label, earlier tokens) for tokens in any column order.

    `valid` (S, V) marks the codes seen in training, `orders` (M, S) lists token slots in reading order. With
    `fixed`, the network is also told which of the M orders it is reading."""

    def __init__(self, valid: torch.Tensor, orders: torch.Tensor, fixed: bool, cfg: dict[str, Any]):
        super().__init__()
        slots, vocab = valid.shape
        d, layers = int(cfg["width"]), int(cfg["n_layers"])
        self.slots, self.vocab, self.fixed = slots, vocab, fixed
        self.register_buffer("valid", valid)
        self.register_buffer("orders", orders)
        self.label = nn.Embedding(2, d)
        self.token = nn.Embedding(slots * vocab, d)
        self.slot, self.pos = nn.Embedding(slots, d), nn.Embedding(slots, d)
        self.order = nn.Embedding(len(orders), d) if fixed else None
        self.blocks = nn.ModuleList(Block(d, int(cfg["n_heads"]), int(cfg["ff_mult"]), float(cfg["dropout"]))
                                    for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head_w = nn.Parameter(torch.empty(slots, d, vocab))
        self.head_b = nn.Parameter(torch.zeros(slots, 1, vocab))
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=EMBED_STD)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.head_w, std=0.02)
        for b in self.blocks:                                 # GPT-2 style: residual branches start small
            for lin in (b.out, b.down):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * layers))
        with torch.no_grad():                                 # codes never seen in training carry no information
            self.token.weight[~valid.reshape(-1)] = 0.0

    def log_probs(self, codes: torch.Tensor, label: torch.Tensor, order: torch.Tensor,
                  order_id: torch.Tensor | None) -> torch.Tensor:
        """codes (B, S) by slot, order (B, S) or (1, S) slot numbers in reading order -> logits (S, B, V)."""
        b, s = codes.shape
        order = order.expand(b, s)
        prev = order[:, :-1]
        tokens = self.token(codes.gather(1, prev) + prev * self.vocab)
        x = torch.cat([self.label(label)[:, None], tokens], 1) + self.slot(order) + self.pos.weight
        if self.order is not None:
            x = x + self.order(order_id)[:, None]
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        with torch.autocast(x.device.type, enabled=False):    # 8-bit mantissas are too coarse for log-ratios
            place = order.argsort(1)                          # where in the sequence each slot is predicted
            h = x.float().gather(1, place[..., None].expand(-1, -1, x.shape[-1])).transpose(0, 1)
            z = torch.baddbmm(self.head_b.expand(-1, b, -1), h, self.head_w)
            return z.masked_fill(~self.valid[:, None], MASKED)

    def param_groups(self, wd: float) -> list[dict[str, Any]]:
        decay = [p for n, p in self.named_parameters() if p.ndim >= 2 and n != "head_b"]
        plain = [p for n, p in self.named_parameters() if p.ndim < 2 or n == "head_b"]
        return [dict(params=decay, weight_decay=wd), dict(params=plain, weight_decay=0.0)]


def random_orders(n: int, columns: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """n random column orders as slot numbers (n, S). Tokens of one column stay together, in their own order."""
    dev = columns.device
    rank = torch.rand(n, int(columns.max()) + 1, generator=gen, device=dev).argsort(1).argsort(1)
    return _slot_order(rank, columns)


def _slot_order(rank: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
    s = len(columns)
    return (rank[:, columns] * s + torch.arange(s, device=columns.device)).argsort(1)


def scoring_orders(n: int, columns: torch.Tensor, fixed: bool, gen: torch.Generator) -> torch.Tensor:
    """n orders in forward/backward pairs, so each pair of columns is read both ways equally often. Fixed-order
    nets start with the frame's own column order."""
    c = int(columns.max()) + 1
    rank = torch.rand((n + 1) // 2, c, generator=gen, device=columns.device).argsort(1).argsort(1)
    if fixed:
        rank[0] = torch.arange(c, device=columns.device)
    return _slot_order(torch.stack([rank, c - 1 - rank], 1).reshape(-1, c)[:n], columns)


def one_cycle(t: float) -> float:
    """Learning-rate factor at progress t in [0, 1]: cosine warm-up to 1, then cosine decay to 0."""
    if t < WARMUP:
        return 1 / START_DIV + (1 - 1 / START_DIV) * 0.5 * (1 - math.cos(math.pi * t / WARMUP))
    return 0.5 * (1 + math.cos(math.pi * (t - WARMUP) / (1 - WARMUP)))


@contextlib.contextmanager
def _fast_matmul():
    """TF32 for the float32 output layer; restores the caller's setting."""
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(before)


def _amp(dev: torch.device):
    return torch.autocast(dev.type, dtype=torch.bfloat16,
                          enabled=dev.type == "cuda" and torch.cuda.is_bf16_supported())


def train(net: GenTF, codes: torch.Tensor, y: torch.Tensor, columns: torch.Tensor, cfg: dict[str, Any], *,
          epochs: int, batch: int, gen: torch.Generator) -> list[float]:
    """Trains in place for a fixed number of epochs and returns the mean loss (nats per row) of each epoch."""
    dev, n = codes.device, len(codes)
    batch = min(batch, n)
    steps, lr, clip = n // batch, float(cfg["lr"]), float(cfg["grad_clip"] or 0)
    opt = torch.optim.AdamW(net.param_groups(float(cfg["wd"])), lr=lr, fused=dev.type == "cuda")
    net.train()
    history, t0 = [], time.time()
    with _fast_matmul():
        for epoch in range(epochs):
            shuffle = torch.randperm(n, generator=gen, device=dev)
            total = torch.zeros((), device=dev)
            for s in range(steps):
                for g in opt.param_groups:
                    g["lr"] = lr * one_cycle((epoch * steps + s) / (epochs * steps))
                idx = shuffle[s * batch:(s + 1) * batch]
                row, order_id = codes[idx].long(), None
                if net.fixed:
                    order_id = torch.randint(len(net.orders), (batch,), generator=gen, device=dev)
                    order = net.orders[order_id]
                else:
                    order = random_orders(batch, columns, gen)
                with _amp(dev):
                    z = net.log_probs(row, y[idx], order, order_id)
                loss = F.cross_entropy(z.reshape(-1, net.vocab), row.T.reshape(-1), reduction="sum") / batch
                opt.zero_grad(set_to_none=True)
                (loss / net.slots).backward()
                if clip:
                    nn.utils.clip_grad_norm_(net.parameters(), clip)
                opt.step()
                total += loss.detach()
            history.append(float(total) / steps)              # the only host sync of the epoch
            if not math.isfinite(history[-1]):
                raise RuntimeError("GenTF training diverged (non-finite loss). Try a lower lr.")
            log.info("epoch %d/%d loss %.4f %.1fs", epoch + 1, epochs, history[-1], time.time() - t0)
    return history


@torch.no_grad()
def score(net: GenTF, codes: torch.Tensor, n_orders: int | None, rows: int) -> torch.Tensor:
    """log P(token | label 1, ...) - log P(token | label 0, ...) per row and slot, averaged over the orders.

    Both labels of a batch run together because they share their value tokens. Tokens never seen in training
    count as no evidence."""
    net.eval()
    orders = net.orders[:n_orders]
    out = torch.zeros(codes.shape, device=codes.device)
    with _fast_matmul():
        for i in range(0, len(codes), rows):
            row = codes[i:i + rows].long()
            b = len(row)
            both, label = row.repeat(2, 1), torch.arange(2, device=row.device).repeat_interleave(b)
            known = net.valid.gather(1, row.T)                                     # (S, B)
            for m, order in enumerate(orders):
                with _amp(row.device):
                    z = net.log_probs(both, label, order[None], torch.full_like(label, m) if net.fixed else None)
                lp = z.log_softmax(-1).gather(2, both.T[..., None])[..., 0]        # (S, 2B)
                out[i:i + b] += ((lp[:, b:] - lp[:, :b]) * known).T
    return out / len(orders)
