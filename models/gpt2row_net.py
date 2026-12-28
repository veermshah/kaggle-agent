"""GPT-2 in plain PyTorch with a cut vocabulary, its training loop and its scoring loop. Imported only by
`models/gpt2row.py`, which explains the method.

Rows are padded on the right. With causal attention padding can never influence the tokens before it, so no mask is
needed and the fastest attention kernel applies.
"""
from __future__ import annotations

import contextlib
import logging
import math
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from models.gentf_net import _amp, _fast_matmul
from models.gpt2_files import load_config

log = logging.getLogger("kaggle_agent.neural")

SCORE_TOKENS = 2 ** 15        # tokens per scoring batch, both labels together
SORT_BATCHES = 64             # rows of this many batches are sorted by length before they are cut into batches
IGNORE = -100
LOG_EVERY = 2_000             # steps


class Block(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.ln_1, self.ln_2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        p = self.p if self.training else 0.0                  # SDPA applies dropout_p even in eval mode
        q, k, v = self.qkv(self.ln_1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(b, t, d)), p, self.training)
        h = self.down(F.gelu(self.up(self.ln_2(x)), approximate="tanh"))
        return x + F.dropout(h, p, self.training)


class GPT2(nn.Module):
    """GPT-2 whose output layer is its token embedding, as in the original."""

    def __init__(self, vocab: int, positions: int, d: int, layers: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.p = dropout
        self.wte, self.wpe = nn.Embedding(vocab, d), nn.Embedding(positions, d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (B, T) -> the last hidden states (B, T, d)."""
        x = self.wte(ids) + self.wpe.weight[:ids.shape[1]]
        x = F.dropout(x, self.p, self.training)
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)

    def token_loss(self, h: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """-log P(target) at every position, 0 where the target is IGNORE. In float32: the 8-bit mantissas of
        bfloat16 are too coarse for log-ratios."""
        with torch.autocast(h.device.type, enabled=False):
            z = h.float() @ self.wte.weight.float().T
            return F.cross_entropy(z.reshape(-1, z.shape[-1]), targets.reshape(-1), ignore_index=IGNORE,
                                   reduction="none").view(targets.shape)

    @classmethod
    def from_state(cls, state: dict[str, torch.Tensor], heads: int) -> "GPT2":
        layers = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
        with torch.device("meta"):
            net = cls(*state["wte.weight"].shape[:1], *state["wpe.weight"].shape, layers, heads)
        net.load_state_dict({k: v.float() for k, v in state.items()}, assign=True)
        return net.eval()

    @classmethod
    def from_pretrained(cls, folder: Path, text: Any, dropout: float,
                        first: tuple[Any, dict[str, np.ndarray]] | None = None) -> "GPT2":
        """GPT-2's weights with the vocabulary of `text`. With `first` = (its RowText, its weights), continue from
        those; tokens and names it never had start from GPT-2."""
        from safetensors.torch import load_file
        raw = {k.removeprefix("transformer."): v for k, v in load_file(str(folder / "model.safetensors")).items()}
        cfg, full = load_config(folder), raw["wte.weight"].float()
        wte = torch.cat([full[torch.as_tensor(text.vocab).long()],
                         torch.stack([full[torch.tensor(ids)].mean(0) for ids in text.name_ids])])
        if first:
            own, weights = first
            state = {k: torch.as_tensor(v) for k, v in weights.items()}
            row = {key: i for i, key in enumerate(_token_keys(own))}
            for i, key in enumerate(_token_keys(text)):
                if key in row:
                    wte[i] = state["wte.weight"][row[key]]
            state["wte.weight"] = wte
        else:
            state = {"wte.weight": wte, "wpe.weight": raw["wpe.weight"]}
            state |= {f"ln_f.{p}": raw[f"ln_f.{p}"] for p in ("weight", "bias")}
            parts = {"ln_1": "ln_1", "ln_2": "ln_2", "attn.c_attn": "qkv", "attn.c_proj": "out", "mlp.c_fc": "up",
                     "mlp.c_proj": "down"}
            for i in range(int(cfg["n_layer"])):
                for old, new in parts.items():
                    w = raw[f"h.{i}.{old}.weight"]
                    # GPT-2 stores its linear layers as (inputs, outputs).
                    state[f"blocks.{i}.{new}.weight"] = w if w.ndim == 1 else w.T.contiguous()
                    state[f"blocks.{i}.{new}.bias"] = raw[f"h.{i}.{old}.bias"]
        net = cls.from_state(state, int(cfg["n_head"]))
        net.p = dropout
        for block in net.blocks:
            block.p = dropout
        return net


def _token_keys(text: Any) -> list[tuple[str, Any]]:
    """What each token of a vocabulary is, comparable between vocabularies."""
    return [("token", int(t)) for t in text.vocab] + [("name", c) for c in text.names[:-1]] + [("label", None)]


@contextlib.contextmanager
def seeded(seed: int, dev: torch.device) -> Iterator[torch.Generator]:
    """Fixed random state inside, the caller's outside."""
    with torch.random.fork_rng(devices=[0] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        yield torch.Generator(device=dev).manual_seed(seed)


# Rows as tokens

class Rows:
    """Encoded rows on the device. Writes them out as token sequences in any column order."""

    def __init__(self, codes: np.ndarray, pieces: np.ndarray, text: Any, dev: torch.device,
                 y: np.ndarray | None = None):
        n, self.c = codes.shape
        label = np.full((2, max(pieces.shape[1], len(text.label_pieces[0]))), -1, dtype="int32")
        for i, p in enumerate(text.label_pieces):
            label[i, :len(p)] = p
        pieces = np.pad(pieces, ((0, 0), (0, label.shape[1] - pieces.shape[1])), constant_values=-1)
        self.label_len = len(text.label_pieces[0])
        # Tokens per row, label included. The same in every order.
        self.lengths = (pieces >= 0).sum(1)[codes].sum(1) + self.label_len
        self.end, self.dev, self.n = text.end, dev, n
        self.pieces = torch.as_tensor(np.concatenate([pieces, label]), device=dev).long()
        self.labels = self.pieces[len(pieces):, :self.label_len]
        # The label's piece is one more column, numbered c.
        side = np.zeros(n, dtype="int64") if y is None else np.asarray(y, dtype="int64")
        self.codes = torch.as_tensor(np.column_stack([codes, side + len(pieces)]).astype("int32"), device=dev)
        self.seen = torch.as_tensor(text.seen, device=dev)

    def write(self, rows: torch.Tensor, order: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokens and the column of each token, (B, width). `order` (B, c + 1) or (1, c + 1) lists columns in reading
        order, the label being number c. After the last token follow end tokens, whose column is c + 1."""
        order = order.expand(len(rows), -1)
        t = self.pieces[self.codes[rows].long().gather(1, order)]                          # (B, c + 1, W)
        used = t >= 0
        at = used.flatten(1).long().cumsum(1) - 1
        at = torch.where(used.flatten(1), at, width)                                      # padding goes to a spare cell
        ids = torch.full((len(rows), width + 1), self.end, device=self.dev)
        column = torch.full_like(ids, self.c + 1)
        ids.scatter_(1, at, t.flatten(1).clamp(min=0))
        column.scatter_(1, at, order[..., None].expand_as(t).flatten(1))
        ids[:, width], column[:, width] = self.end, self.c + 1
        return ids[:, :width], column[:, :width]

    def label_first(self, order: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.concatenate([[self.c], order]), device=self.dev).long()[None]


def epoch_batches(lengths: np.ndarray, batch: int, rng: np.random.Generator) -> np.ndarray:
    """(steps, batch) row numbers for one epoch: random batches of rows with similar lengths, in random order. The
    incomplete last batch is dropped."""
    steps = len(lengths) // batch
    rows = rng.permutation(len(lengths))[:steps * batch]
    chunk = SORT_BATCHES * batch
    rows = np.concatenate([part[np.argsort(lengths[part], kind="stable")]
                           for part in (rows[i:i + chunk] for i in range(0, len(rows), chunk))])
    return rows.reshape(steps, batch)[rng.permutation(steps)]


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warm-up, then linear decay to 0."""
    warmup = min(warmup, total // 10)
    return min((step + 1) / max(1, warmup), (total - step) / max(1, total - warmup))


def train(net: GPT2, rows: Rows, order: np.ndarray | None, cfg: dict[str, Any], *, epochs: int, batch: int, lr: float,
          gen: torch.Generator, seed: int, max_steps: int | None = None) -> list[float]:
    """Trains in place for a fixed number of epochs and returns the mean loss (nats per token) of each. The columns
    are read in `order` after the label, or without one in a new random order per row, the label among them."""
    dev, n, batch = rows.dev, rows.n, min(batch, rows.n)
    if rows.lengths.max() > net.wpe.num_embeddings:
        raise ValueError(f"A row takes {rows.lengths.max()} tokens, but GPT-2 reads at most {net.wpe.num_embeddings}; "
                         "drop text columns")
    steps, clip = n // batch, float(cfg["grad_clip"] or 0)
    total, warmup, done = steps * epochs, int(cfg["warmup_steps"]), 0
    rng = np.random.default_rng(seed)
    fixed = None if order is None else rows.label_first(order)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(cfg["wd"]), fused=dev.type == "cuda")
    net.train()
    history, t0 = [], time.time()
    with _fast_matmul():
        for epoch in range(epochs):
            plan = epoch_batches(rows.lengths, batch, rng)
            widths = rows.lengths[plan].max(1).tolist()
            plan_t = torch.as_tensor(plan, device=dev)
            length_t = torch.as_tensor(rows.lengths, device=dev)
            running = torch.zeros((), device=dev)
            for s in range(steps):
                for g in opt.param_groups:
                    g["lr"] = lr * lr_factor(done, total, warmup)
                idx = plan_t[s]
                reading = fixed if fixed is not None else torch.rand(batch, rows.c + 1, generator=gen,
                                                                     device=dev).argsort(1)
                ids, _ = rows.write(idx, reading, widths[s] + 1)
                # The first end token is a target too, the padding after it is not.
                past = torch.arange(1, widths[s] + 1, device=dev) > length_t[idx][:, None]
                target = ids[:, 1:].masked_fill(past, IGNORE)
                with _amp(dev):
                    h = net(ids[:, :-1])
                loss = net.token_loss(h, target).sum() / (~past).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if clip:
                    nn.utils.clip_grad_norm_(net.parameters(), clip)
                opt.step()
                running += loss.detach()
                done += 1
                if done % LOG_EVERY == 0:
                    speed = done * batch / (time.time() - t0)
                    log.info("gpt2row: step %d/%d, %.0f rows/s, %.0f min left", done, total, speed,
                             (total - done) * batch / speed / 60)
                if done == max_steps:
                    break
            history.append(float(running) / (s + 1))
            if not math.isfinite(history[-1]):
                raise RuntimeError("gpt2row training diverged (non-finite loss). Try a lower lr.")
            log.info("gpt2row: epoch %d/%d loss %.5f %.1fs", epoch + 1, epochs, history[-1], time.time() - t0)
            if done == max_steps:
                break
    return history


@torch.no_grad()
def score(net: GPT2, rows: Rows, order: np.ndarray, tokens: int) -> torch.Tensor:
    """(rows, columns) log P(column | label 1, columns before) - log P(column | label 0, columns before).

    Everything about a batch but the label's own token is prepared once and both labels run together. A token its
    column never had in training counts as no evidence. The end token belongs to the column read last.

    In float16, not the bfloat16 of training: at the same speed its error against float32 is six times smaller."""
    net.eval()
    dev, m = rows.dev, rows.label_len
    out = torch.zeros(rows.n, rows.c + 2, device=dev)
    by_length = np.argsort(rows.lengths, kind="stable")
    if rows.lengths[by_length[-1]] > net.wpe.num_embeddings:
        raise ValueError(f"A row takes {rows.lengths[by_length[-1]]} tokens, but GPT-2 reads at most "
                         f"{net.wpe.num_embeddings}")
    fixed, length_t, i = rows.label_first(order), torch.as_tensor(rows.lengths, device=dev), 0
    seen = torch.cat([rows.seen[:-2], torch.zeros_like(rows.seen[:1]), rows.seen[-1:]])     # the label is no evidence
    with _fast_matmul():
        while i < rows.n:
            width = int(rows.lengths[by_length[i]])
            size = max(1, tokens // (2 * width))
            width = int(rows.lengths[by_length[min(i + size, rows.n) - 1]])
            idx = torch.as_tensor(by_length[i:i + size], device=dev)
            ids, column = rows.write(idx, fixed, width + 1)
            both = ids.repeat(2, 1)
            both[:, :m] = rows.labels.repeat_interleave(len(idx), 0)
            target, column = ids[:, 1:], column[:, 1:]
            use = seen[column, target] & (torch.arange(1, width + 1, device=dev) <= length_t[idx][:, None])
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                h = net(both[:, :-1])
            lp = -net.token_loss(h, target.masked_fill(~use, IGNORE).repeat(2, 1))
            out[idx] = out[idx].scatter_add(1, column, lp[len(idx):] - lp[:len(idx)])
            i += size
    out[:, int(order[-1])] += out[:, rows.c + 1]
    return out[:, :rows.c]
