"""PyTorch modules and the training loop behind `models/neural.py`. Imported lazily: this file needs torch.

Two architectures, written from their papers and reference code:
- RealMLP-TD (Holzmueller et al. 2024, "Better by Default"; reference: pytabkit). Several independently
  initialized members are trained at once as batched matrices, which costs little more than one on a GPU.
- TabM with piecewise-linear embeddings (Gorishniy et al. 2024; reference: the `tabm` and
  `rtdl_num_embeddings` packages). One shared MLP whose k members differ by cheap per-member scalings.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

log = logging.getLogger("kaggle_agent.neural")


# Shared input pieces

class CatEncoder(nn.Module):
    """One-hot for small categories, learned embeddings for larger ones. Code 0 means missing/unseen/rare and
    always contributes zeros, so a category that never occurred in training cannot inject noise."""

    def __init__(self, cards: list[int], onehot_max: int, d_emb: int, members: int | None):
        super().__init__()
        self.members = members
        self.oh = [i for i, c in enumerate(cards) if c - 1 <= onehot_max]
        self.em = [i for i, c in enumerate(cards) if c - 1 > onehot_max]
        oh_cards, em_cards = [cards[i] for i in self.oh], [cards[i] for i in self.em]
        self.register_buffer("oh_off", torch.tensor([0, *np.cumsum(oh_cards)[:-1]], dtype=torch.long))
        self.register_buffer("em_off", torch.tensor([0, *np.cumsum(em_cards)[:-1]], dtype=torch.long))
        keep = torch.ones(sum(oh_cards), dtype=torch.bool)
        if oh_cards:
            keep[self.oh_off] = False
        self.register_buffer("oh_keep", keep.nonzero().squeeze(-1))
        self.d_emb = d_emb
        if self.em:
            shape = (members, sum(em_cards), d_emb) if members else (sum(em_cards), d_emb)
            self.emb = nn.Parameter(torch.randn(shape))
            alive = torch.ones(sum(em_cards), 1)
            alive[self.em_off] = 0.0
            self.register_buffer("alive", alive)
        self.widths = [c - 1 for c in oh_cards] + [d_emb] * len(em_cards)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """x: (..., n_cat) codes; with members, the leading dimension is the member."""
        out = []
        if self.oh:
            codes = x[..., self.oh] + self.oh_off
            hot = torch.zeros(*x.shape[:-1], int(self.oh_keep.numel() + len(self.oh)), device=x.device)
            out.append(hot.scatter_(-1, codes, 1.0)[..., self.oh_keep])
        if self.em:
            codes = x[..., self.em] + self.em_off
            table = self.emb * self.alive
            if self.members:
                codes = codes + (torch.arange(self.members, device=x.device) * table.shape[1])[:, None, None]
            out.append(F.embedding(codes, table.reshape(-1, self.d_emb)).flatten(-2))
        return out


# RealMLP

class PBLD(nn.Module):
    """Periodic-bias-linear-densenet embedding: [x, linear(cos(2 pi w x + b))] for every numeric feature."""

    def __init__(self, k: int, n_feat: int, hidden: int, d_out: int, sigma: float):
        super().__init__()
        self.w1 = nn.Parameter(sigma * torch.randn(k, 1, n_feat, hidden))
        self.b1 = nn.Parameter(math.pi * (2 * torch.rand(k, 1, n_feat, hidden) - 1))
        self.w2 = nn.Parameter((2 * torch.rand(k, n_feat, hidden, d_out - 1) - 1) / math.sqrt(hidden))
        self.b2 = nn.Parameter((2 * torch.rand(k, 1, n_feat, d_out - 1) - 1) / math.sqrt(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:       # (K, B, F) -> (K, B, F * d_out)
        h = torch.cos(2 * math.pi * x[..., None] * self.w1 + self.b1)
        k, b, f, d = h.shape
        h = h.transpose(1, 2).reshape(k * f, b, d) @ self.w2.reshape(k * f, d, -1)
        h = h.reshape(k, f, b, -1).transpose(1, 2) + self.b2
        return torch.cat([h.flatten(-2), x], dim=-1)


class NTKLinear(nn.Module):
    def __init__(self, k: int, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(k, d_in, d_out))
        self.bias = nn.Parameter(torch.zeros(k, 1, d_out))
        self.gain = 1 / math.sqrt(d_in)

    def forward(self, x):
        return torch.baddbmm(self.bias.expand(-1, x.shape[1], -1), x, self.weight, alpha=self.gain)

    @torch.no_grad()
    def init_from(self, x):
        """Data-driven init: unit-variance pre-activations and 'he+5' biases (kinks placed inside the data)."""
        out = (x @ self.weight) * self.gain
        self.weight /= out.std(dim=1, keepdim=True, correction=0).clamp_min(1e-6)
        out = (x @ self.weight) * self.gain
        k, n, d = out.shape
        idx = torch.randint(0, n, (k, 5, d), device=x.device)
        w = torch.empty(k, 5, d, device=x.device).exponential_()
        self.bias.copy_(-(out.gather(1, idx) * w / w.sum(1, keepdim=True)).sum(1, keepdim=True))


class RealMLP(nn.Module):
    shared_batch = False        # every member sees its own shuffling of the data

    def __init__(self, n_num: int, cards: list[int], d_out: int, cfg: dict[str, Any], task: str, **_):
        super().__init__()
        k, width, layers = int(cfg["n_ens"]), int(cfg["width"]), int(cfg["n_layers"])
        self.k = k
        self.num = PBLD(k, n_num, int(cfg["plr_hidden"]), int(cfg["plr_out"]), float(cfg["plr_sigma"])) if n_num else None
        self.cat = CatEncoder(cards, int(cfg["onehot_max"]), int(cfg["embedding_size"]), k) if cards else None
        d = n_num * int(cfg["plr_out"]) + (sum(self.cat.widths) if self.cat else 0)
        self.scale = nn.Parameter(torch.ones(k, 1, d))
        sizes = [d] + [width] * layers
        self.layers = nn.ModuleList(NTKLinear(k, a, b) for a, b in zip(sizes, sizes[1:]))
        self.acts = nn.ParameterList(torch.ones(k, 1, width) for _ in range(layers))
        self.head = NTKLinear(k, sizes[-1], d_out)
        self.act = {"selu": F.selu, "mish": F.mish, "silu": F.silu, "relu": F.relu, "gelu": F.gelu}[cfg["act"]]
        self.p_drop = 0.0

    def features(self, x_num, x_cat):
        parts = [self.num(x_num)] if self.num is not None else []
        if self.cat is not None:
            parts += self.cat(x_cat)
        return torch.cat(parts, dim=-1) * self.scale

    def forward(self, x_num, x_cat):                          # (K, B, F) -> (K, B, C)
        x = self.features(x_num, x_cat)
        for lin, a in zip(self.layers, self.acts):
            x = lin(x)
            x = x + (self.act(x) - x) * a
            if self.training and self.p_drop > 0:
                x = F.dropout(x, self.p_drop)
        with torch.autocast(x.device.type, enabled=False):    # bf16 logits would tie predictions
            return self.head(x.float())

    @torch.no_grad()
    def init_from(self, x_num, x_cat):
        x = self.features(x_num, x_cat)
        for lin, a in zip(self.layers, self.acts):
            lin.init_from(x)
            x = self.act(lin(x))
        self.head.init_from(x)

    def param_groups(self, cfg):
        lr, wd = float(cfg["lr"]), float(cfg["wd"])
        slow = [*self.acts]
        plr = list(self.num.parameters()) if self.num is not None else []
        biases = [m.bias for m in [*self.layers, self.head]]
        weights = [m.weight for m in [*self.layers, self.head]]
        emb = [self.cat.emb] if self.cat is not None and self.cat.em else []
        return [dict(params=weights, lr=lr, weight_decay=wd), dict(params=biases, lr=0.1 * lr, weight_decay=0.0),
                dict(params=[self.scale], lr=6 * lr, weight_decay=wd), dict(params=slow, lr=0.1 * lr, weight_decay=wd),
                dict(params=plr, lr=float(cfg["plr_lr_factor"]) * lr, weight_decay=wd),
                dict(params=emb, lr=lr * float(cfg["emb_lr_factor"]), weight_decay=wd)]


# TabM

class PiecewiseLinear(nn.Module):
    """Piecewise-linear embeddings, version B of rtdl_num_embeddings: a linear embedding plus a
    zero-initialized map of the piecewise-linear encoding over quantile bins."""

    def __init__(self, n_feat: int, n_bins: int, d: int, bins: list[np.ndarray] | None):
        super().__init__()
        self.register_buffer("w", torch.zeros(n_feat, n_bins))
        self.register_buffer("b", torch.zeros(n_feat, n_bins))
        self.register_buffer("lo", torch.zeros(n_feat, n_bins))
        self.register_buffer("hi", torch.ones(n_feat, n_bins))
        if bins is not None:
            for i, edges in enumerate(bins):
                e = torch.as_tensor(edges, dtype=torch.float32)
                m = len(e) - 1
                self.w[i, :m], self.b[i, :m] = 1 / e.diff(), -e[:-1] / e.diff()
                self.lo[i, 0], self.hi[i, m - 1] = -math.inf, math.inf      # extrapolate at both ends
        self.lin_w = nn.Parameter(torch.empty(n_feat, d).uniform_(-d ** -0.5, d ** -0.5))
        self.lin_b = nn.Parameter(torch.empty(n_feat, d).uniform_(-d ** -0.5, d ** -0.5))
        self.map = nn.Parameter(torch.zeros(n_feat, n_bins, d))

    def forward(self, x):                                     # (B, F) -> (B, F, d)
        enc = torch.addcmul(self.b, self.w, x[..., None]).clamp(self.lo, self.hi)
        return torch.addcmul(self.lin_b, self.lin_w, x[..., None]) + \
            (enc.transpose(0, 1) @ self.map).transpose(0, 1)


class BatchEnsembleLinear(nn.Module):
    """A shared linear layer with per-member input scaling r, output scaling s and bias."""

    def __init__(self, k: int, d_in: int, d_out: int, first_chunks: list[int] | None = None):
        super().__init__()
        bound = d_in ** -0.5
        self.weight = nn.Parameter(torch.empty(d_out, d_in).uniform_(-bound, bound))
        r = torch.ones(k, d_in)
        if first_chunks:                                      # one random scale per feature and member
            r = torch.repeat_interleave(torch.randn(k, len(first_chunks)), torch.tensor(first_chunks), dim=1)
        self.r, self.s = nn.Parameter(r), nn.Parameter(torch.ones(k, d_out))
        self.bias = nn.Parameter(torch.empty(d_out).uniform_(-bound, bound).repeat(k, 1))

    def forward(self, x):                                     # (B, K, D)
        return F.linear(x * self.r, self.weight) * self.s + self.bias


class TabM(nn.Module):
    shared_batch = True

    def __init__(self, n_num: int, cards: list[int], d_out: int, cfg: dict[str, Any], task: str,
                 bins: list[np.ndarray] | None = None, n_bins: int = 1):
        super().__init__()
        self.k, d, width = int(cfg["k"]), int(cfg["d_embedding"]), int(cfg["width"])
        self.num = PiecewiseLinear(n_num, n_bins, d, bins) if n_num else None
        self.cat = CatEncoder(cards, int(cfg["onehot_max"]), d, None) if cards else None
        chunks = [d] * n_num + (self.cat.widths if self.cat else [])
        sizes = [sum(chunks)] + [width] * int(cfg["n_layers"])
        self.layers = nn.ModuleList(BatchEnsembleLinear(self.k, a, b, chunks if i == 0 else None)
                                    for i, (a, b) in enumerate(zip(sizes, sizes[1:])))
        bound = width ** -0.5
        self.head_w = nn.Parameter(torch.empty(self.k, width, d_out).uniform_(-bound, bound))
        self.head_b = nn.Parameter(torch.empty(self.k, d_out).uniform_(-bound, bound))
        self.p_drop = 0.0

    def forward(self, x_num, x_cat):                          # (B, F) -> (K, B, C)
        parts = [self.num(x_num).flatten(1)] if self.num is not None else []
        if self.cat is not None:
            parts += self.cat(x_cat)
        x = torch.cat(parts, dim=-1)[:, None].expand(-1, self.k, -1)
        for lin in self.layers:
            x = F.relu(lin(x))
            if self.training and self.p_drop > 0:
                x = F.dropout(x, self.p_drop)
        with torch.autocast(x.device.type, enabled=False):
            return x.float().transpose(0, 1) @ self.head_w + self.head_b[:, None]

    def init_from(self, x_num, x_cat):
        pass

    def param_groups(self, cfg):
        decay, plain = [], []
        for name, p in self.named_parameters():
            (plain if name.endswith(("bias", ".r", ".s", "_b")) else decay).append(p)
        lr = float(cfg["lr"])
        return [dict(params=decay, lr=lr, weight_decay=float(cfg["wd"])), dict(params=plain, lr=lr, weight_decay=0.0)]


ARCHS = {"realmlp": RealMLP, "tabm": TabM}


# Schedules, metrics, training

def _flat_cos(t: float) -> float:
    return 1.0 if t < 0.5 else 0.5 * (1 + math.cos(math.pi * (2 * t - 1)))


SCHEDULES: dict[str, Callable[[float], float]] = {
    "constant": lambda t: 1.0,
    "cos": lambda t: 0.5 * (1 + math.cos(math.pi * t)),
    "flat_cos": _flat_cos,
    "coslog4": lambda t: 0.5 * (1 - math.cos(2 * math.pi * math.log2(1 + 15 * t))),
}


def _auc(y: torch.Tensor, p: torch.Tensor) -> float:
    """Exact ROC AUC with ties handled by average ranks."""
    _, inv, cnt = torch.unique(p, return_inverse=True, return_counts=True)
    end = cnt.cumsum(0).double()
    ranks = (end - (cnt - 1) / 2.0)[inv]
    pos = y.sum().double()
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return float((ranks[y.bool()].sum() - pos * (pos + 1) / 2) / (pos * neg))


def val_score(metric: str, y: torch.Tensor, pred: torch.Tensor) -> float:
    """Higher is better for every metric (losses are negated). pred: probabilities (n, C) or values (n,)."""
    if metric == "auc":
        return _auc(y, pred[:, 1])
    if metric == "logloss":
        return -float(-pred.gather(1, y[:, None]).clamp_min(1e-15).log().mean())
    if metric == "accuracy":
        return float((pred.argmax(1) == y).double().mean())
    if metric == "mae":
        return -float((pred - y).abs().mean())
    return -float(((pred - y) ** 2).mean().sqrt())


@torch.no_grad()
def predict_batches(net: nn.Module, x_num: torch.Tensor, x_cat: torch.Tensor, regression: bool,
                    batch: int = 8192) -> torch.Tensor:
    """Member-averaged predictions in float32: probabilities (n, C), or values (n,) for regression."""
    net.eval()
    out = []
    for i in range(0, len(x_num), batch):
        a, b = x_num[i:i + batch], x_cat[i:i + batch]
        if not net.shared_batch:
            a, b = a.expand(net.k, *a.shape), b.expand(net.k, *b.shape)
        z = net(a, b)
        out.append(z[..., 0].mean(0) if regression else z.double().softmax(-1).mean(0))
    return torch.cat(out)


def train(net: nn.Module, data: dict[str, torch.Tensor], cfg: dict[str, Any], *, regression: bool, metric: str,
          epochs: int, batch: int, gen: torch.Generator) -> tuple[dict[str, torch.Tensor], int, list[float]]:
    """Minibatch training on tensors that already live on the device. Returns the best epoch's weights."""
    x_num, x_cat, y = data["num"], data["cat"], data["y"]
    dev, n, k = y.device, len(y), net.k
    head = torch.randperm(n, generator=gen, device=dev)[:4096]
    a, b = x_num[head], x_cat[head]
    net.init_from(*((a, b) if net.shared_batch else (a.expand(k, *a.shape), b.expand(k, *b.shape))))

    groups = [g for g in net.param_groups(cfg) if g["params"]]
    base = [(g["lr"], g["weight_decay"]) for g in groups]
    opt = torch.optim.AdamW(groups, betas=(0.9, float(cfg["beta2"])), fused=dev.type == "cuda")
    lr_at, reg_at = SCHEDULES[cfg["lr_sched"]], SCHEDULES[cfg["reg_sched"]]
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    steps = max(1, n // batch)
    batch = min(batch, n)
    smooth, clip = float(cfg["label_smoothing"]), float(cfg["grad_clip"] or 0)
    patience = int(cfg["patience"] or 0)
    best, best_epoch, best_state, history = -math.inf, 0, None, []
    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        if net.shared_batch:
            order = torch.randperm(n, generator=gen, device=dev)
        else:
            order = torch.rand(k, n, generator=gen, device=dev).argsort(1)
        for s in range(steps):
            t = (epoch * steps + s) / (epochs * steps)
            f_lr, f_reg = lr_at(t), reg_at(t)
            for g, (lr, wd) in zip(opt.param_groups, base):
                g["lr"], g["weight_decay"] = lr * f_lr, wd * f_reg
            net.p_drop = float(cfg["dropout"]) * f_reg
            idx = order[..., s * batch:(s + 1) * batch]
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                z = net(x_num[idx], x_cat[idx])               # (K, B, C)
            target = y[idx].expand(k, -1)
            if regression:
                loss = F.mse_loss(z[..., 0], target)
            else:
                loss = F.cross_entropy(z.reshape(-1, z.shape[-1]), target.reshape(-1), label_smoothing=smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
        score = val_score(metric, data["y_va"], predict_batches(net, data["num_va"], data["cat_va"], regression))
        history.append(score)
        if score > best:
            best, best_epoch = score, epoch + 1
            best_state = {name: p.detach().clone() for name, p in net.state_dict().items()}
        log.info("epoch %d/%d val %s=%.6f best=%.6f@%d %.1fs", epoch + 1, epochs, metric, score, best, best_epoch,
                 time.time() - t0)
        if patience and epoch + 1 - best_epoch >= patience:
            break
    if best_state is None:
        raise RuntimeError(f"Neural training never produced a finite validation {metric} (diverged, or the "
                           "validation fold has one class). Try a lower lr.")
    return best_state, best_epoch, history
