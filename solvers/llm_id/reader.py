"""Fine-tune an open-weights language model to name the author of a passage (LoRA + classification heads).

  python -m solvers.llm_id.reader estimate                                        # memory and time table, no GPU needed
  python -m solvers.llm_id.reader bench --preset 5070ti                           # measured tokens/s and memory on this machine
  python -m solvers.llm_id.reader run --preset 5070ti --train train.csv --pool pool.parquet --out DIR

`run` does everything and can be stopped and started again (it resumes from DIR):
  1. stage 1: one adapter trained on the public pool. The pool has no training prompts, so all folds can share it;
  2. stage 2: for each prompt-grouped fold, a short fine-tune on the other folds, then out-of-fold predictions;
  3. a final adapter from all of train.csv, for the Kaggle notebook;
  4. DIR/<name>.npz with out-of-fold log-probabilities, ready for `baseline cv --reuse --extra DIR/<name>.npz`.

Joint reading. One to four answers to the same prompt go into one sequence and are read without the causal mask, so each
answer is read against the others. A `plain` head sees an answer's features and a `centred` head sees them minus the mean
of its group (what this answer does differently). The idea is the "Bi-Cluster" reader of stupidxie and team "Yang Kuang
Ou", documented by omerfarukmerey ("0.764 | Bi-Cluster Readers from Public Weights"); two-stage training on a public pool is
from nishantdahal ("Two-stage LoRA on the public pool"), and reading several depths from lightningv08's LoRA24. This code is
our own. Models with recurrent layers (Qwen3.8-27B: 3 of 4 layers are linear attention) cannot be read this way; they use
mode "single": one passage per sequence, causal.

test.csv has no prompt ids and few answers per prompt, so out-of-fold passages are scored the same way: split into "virtual
tests" with at most 3 answers per prompt, and grouped by text similarity (grouping.py), mistakes included. Scoring with all
18 answers to a prompt side by side would flatter the reader.
"""
import argparse
import dataclasses
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np

from .cv import balanced_accuracy, bootstrap_ci, prompt_folds
from .grouping import group_passages, virtual_tests
from .labels import K, LABELS, encode

# transformers 5 can fetch layer kernels (third-party code) from the Hub while loading a model. Never do that.
os.environ["USE_HUB_KERNELS"] = "0"

HEADER = "Compare the answers to one prompt and name the language model that wrote each of them.\n"


@dataclasses.dataclass
class Config:
    name: str = "reader"
    base: str = "Qwen/Qwen3-14B-Base"
    mode: str = "joint"                 # joint | single
    quant: str = "nf4"                  # nf4 | none
    keep_layers: float = 1.0            # share of the decoder layers used
    depths: int = 8                     # hidden states read, evenly spaced up to the last kept layer
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.05
    max_passage_tokens: int = 420
    max_group: int = 4
    pack_tokens: int = 1536             # tokens per forward pass
    accumulate: int = 2                 # forward passes per optimizer step
    stage1_per_model: int = 4000        # pool passages per model per epoch (rare models are weighted up)
    stage1_epochs: float = 1.0
    stage2_epochs: float = 2.0
    lr: float = 1e-4                    # LoRA; stage 2 uses half of both rates
    head_lr: float = 1e-4               # norms and heads; 1e-3 made the loss climb after warmup (65,000 inputs per class)
    max_packs: int = 0                  # stop a stage after this many packs (0: no limit); for learning-rate tests
    checkpointing: bool = True          # recompute activations: about 30% slower, far less memory
    seed: int = 0
    centred_weight: float = 0.25        # share of the centred head in the final log-probability
    layout: str = "answers"             # answers: ours | cluster: the published bi-cluster layout (see bicluster.py)
    head_dropout: float = 0.0           # on the vector the heads read; the published readers use 0.25 to 0.3 and none in the LoRA
    smoothing: float = 0.05
    weight_decay: float = 0.01
    centred_loss: float = 1.0           # weight of the centred head's loss
    impostor: float = 0.0               # share of groups that hold one passage of another prompt, as guessed groups do
    stage2_rate: float = 0.5            # stage 2 learning rates relative to stage 1
    stage2_copies: int = 1              # times each passage appears per stage 2 epoch, in other company every time
    params_b: float = 14.77             # only for `estimate`
    hidden: int = 5120


# The published bi-cluster recipe: all layers, dropout on the heads only, small steps on train.csv with many regroupings.
CLUSTER = dict(layout="cluster", keep_layers=1.0, quant="none", checkpointing=False, dropout=0.0, head_dropout=0.25, weight_decay=0.05,
               centred_loss=0.5, impostor=0.05, stage2_rate=0.2, stage2_copies=3, stage2_epochs=1.5, centred_weight=0.15, head_lr=3e-4,
               max_passage_tokens=400, pack_tokens=2048, accumulate=2, stage1_per_model=8000)
SPARK = dict(quant="none", checkpointing=False, pack_tokens=2048, accumulate=2)
PRESETS = {
    # RTX 5070 Ti, 16 GB: 14B in 4 bits. The first choice for this machine.
    "5070ti": Config(name="qwen14b_joint"),
    # Same card, faster and more different from the 14B readers; also the quick check that the whole path works.
    "5070ti-8b": Config(name="qwen8b_joint", base="Qwen/Qwen3-8B-Base", params_b=8.19, hidden=4096, pack_tokens=2048),
    # DGX Spark, 128 GB unified: no quantisation, no checkpointing, first two thirds of the layers (as in the public LoRA24
    # readers). Measured with `bench` on Qwen3-8B: 1,131 tokens/s at 23 GB, against 381 with all layers and checkpointing.
    "spark-qwen8b": Config(name="qwen8b_joint", base="Qwen/Qwen3-8B-Base", keep_layers=0.667, params_b=8.19, hidden=4096, **SPARK),
    "spark-qwen14b": Config(name="qwen14b_joint", keep_layers=0.675, **SPARK),
    "spark-phi4": Config(name="phi4_joint", base="microsoft/phi-4", keep_layers=0.675, params_b=14.66, **SPARK),
    "spark-mistral24b": Config(name="mistral24b_joint", base="mistralai/Mistral-Small-24B-Base-2501", keep_layers=0.7, params_b=23.57, **SPARK),
    "spark-gemma31b": Config(name="gemma31b_joint", base="google/gemma-4-31B", keep_layers=0.7, params_b=30.7, hidden=5376, **SPARK),
    "spark-qwen27b": Config(name="qwen27b_single", base="Qwen/Qwen3.8-27B", mode="single", keep_layers=0.7, params_b=26.9, **SPARK),
    "spark-cluster-qwen14b": Config(name="cluster_qwen14b", **CLUSTER),
    "spark-cluster-phi4": Config(name="cluster_phi4", base="microsoft/phi-4", params_b=14.66, **CLUSTER),
    # CPU smoke test.
    "tiny": Config(name="tiny", base="HuggingFaceTB/SmolLM2-135M", quant="none", rank=8, alpha=16, pack_tokens=1024, accumulate=1,
                   stage1_per_model=40, params_b=0.135, hidden=576),
}

# Sustained training speed in FLOP/s. 5090: 1,100 tokens/s from the timing in nishantdahal's notebook (Qwen3-14B, 27 of 40
# layers, 40k passages in 90 min). The others are scaled from it by the cards' peak rates; 4-bit weights cost about 40%.
# The Spark's number is measured (Qwen3-8B, no checkpointing). The rest are estimates: run `bench` before relying on them.
MACHINES = {"rtx5070ti": (27e12, 16), "dgx-spark": (37e12, 119), "kaggle-t4": (15e12, 15)}
TOKENS_PER_PASSAGE = 160
POOL_ROWS = (15489, 14896, 14736, 14136, 11241, 10622, 7985, 6830, 6491, 5247, 4943, 4846, 4761, 4361, 3634, 3525, 3396, 1745)



def say(*a):
    print(*a, flush=True)


STOP = {"asked": False}


def stop_on_sigterm():
    """Shared machines ask jobs to end with SIGTERM: finish the current step, save, and exit with code 3."""
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(asked=True))


# ---------------------------------------------------------------- data

def make_groups(prompts, rng, sizes=(0.25, 0.30, 0.25, 0.20), rows=None, impostor=0.0):
    """Random groups of passages that share a prompt; sizes[k] is the probability of a group of k + 1.
    About `impostor` of the groups with company swap one passage with another such group."""
    rows = np.arange(len(prompts)) if rows is None else np.asarray(rows)
    order = rows[rng.permutation(len(rows))]
    _, codes = np.unique(np.asarray(prompts)[order], return_inverse=True)
    order = order[np.argsort(codes, kind="stable")]
    codes = np.sort(codes)
    out = []
    for part in np.split(order, np.flatnonzero(np.diff(codes)) + 1):
        i = 0
        while i < len(part):
            k = 1 + int(rng.choice(len(sizes), p=sizes))
            out.append([int(v) for v in part[i:i + k]])
            i += k
    if impostor:
        some = [g for g in out if len(g) > 1 and rng.rand() < impostor]
        for a, b in zip(some[::2], some[1::2]):
            i, j = rng.randint(len(a)), rng.randint(len(b))
            a[i], b[j] = b[j], a[i]
    return [out[i] for i in rng.permutation(len(out))]


def make_packs(groups, lengths, max_tokens):
    """Consecutive groups up to max_tokens per pack. Order is kept, so training packs stay random."""
    packs, cur, used = [], [], 0
    for g in groups:
        n = sum(lengths[i] for i in g)
        if cur and used + n > max_tokens:
            packs.append(cur)
            cur, used = [], 0
        cur.append(g)
        used += n
    return packs + ([cur] if cur else [])


class Tokens:
    """Token ids of every passage, plus the fixed pieces around them."""

    def __init__(self, tokenizer, texts, cfg):
        enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]
        self.head = enc(HEADER)
        self.open = [enc(f"\n[Answer {i + 1}] ") for i in range(cfg.max_group)]
        eos = tokenizer.eos_token_id
        self.close = [eos if eos is not None else tokenizer.pad_token_id]
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.close[0]
        self.ids = [enc(str(t))[: cfg.max_passage_tokens] or list(self.close) for t in texts]
        extra = len(self.head) + max(map(len, self.open)) + 1
        self.lengths = [len(i) + extra for i in self.ids]

    def group(self, rows):
        """(ids, spans): spans are (first, end, eos position) per passage."""
        ids, spans = list(self.head), []
        for j, r in enumerate(rows):
            ids += self.open[j]
            s = len(ids)
            ids += self.ids[r]
            spans.append((s, len(ids), len(ids)))
            ids += self.close
        return ids, spans


def collate(tokens, pack, joint, device="cpu"):
    """One batch. joint: a single row holding every group, block-diagonal mask, positions restarting per group.
    single: one right-padded row per passage and the model's own causal mask."""
    import torch

    rows = [r for g in pack for r in g]
    if joint:
        ids, pos, spans, blocks, group_of = [], [], [], [], []
        for gi, g in enumerate(pack):
            gid, sp = tokens.group(g)
            off = len(ids)
            ids += gid
            pos += range(len(gid))
            blocks.append((off, off + len(gid)))
            spans += [(0, a + off, b + off, c + off) for a, b, c in sp]
            group_of += [gi] * len(g)
        n = len(ids)
        mask = torch.zeros(1, 1, n, n, dtype=torch.bool, device=device)
        for a, b in blocks:
            mask[:, :, a:b, a:b] = True
        batch = {"input_ids": torch.tensor([ids], device=device), "position_ids": torch.tensor([pos], device=device), "attention_mask": mask}
    else:
        seqs = [tokens.group([r]) for r in rows]
        n = max(len(s[0]) for s in seqs)
        batch = {"input_ids": torch.tensor([s + [tokens.pad] * (n - len(s)) for s, _ in seqs], device=device),
                 "attention_mask": torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s, _ in seqs], device=device)}
        spans = [(i, *sp[0]) for i, (_, sp) in enumerate(seqs)]
        group_of = [gi for gi, g in enumerate(pack) for _ in g]
    return rows, batch, spans, torch.tensor(group_of, device=device)


# ---------------------------------------------------------------- model

def add_lora(module, rank, alpha, dropout):
    """Wrap every linear layer (plain or 4-bit) below `module`; returns the number wrapped."""
    import torch
    from torch import nn

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base, self.scale, self.drop = base, alpha / rank, nn.Dropout(dropout)
            dev = base.weight.device
            self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
            self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        def forward(self, x):
            y = self.base(x)
            h = self.drop(x)                      # weights stay float32 for the optimizer, the product uses the model's type
            z = nn.functional.linear(nn.functional.linear(h, self.A.to(h.dtype)), self.B.to(h.dtype))
            return y + (z * self.scale).to(y.dtype)

    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):          # bitsandbytes' Linear4bit is a subclass
            setattr(module, name, LoRALinear(child))
            n += 1
        else:
            n += add_lora(child, rank, alpha, dropout)
    return n


def text_config(config):
    return getattr(config, "text_config", None) or config


def load_backbone(cfg, device, base=None, dtype=None, device_map=None):
    """The base model without its LM head, cut to `keep_layers`, frozen."""
    import torch
    from transformers import AutoConfig, AutoModel

    path = base or cfg.base
    conf = AutoConfig.from_pretrained(path)
    tc = text_config(conf)
    keep = max(2, round(tc.num_hidden_layers * cfg.keep_layers))
    if dtype is None:
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
    if cfg.mode == "joint" and "linear_attention" in (getattr(tc, "layer_types", None) or []):
        raise SystemExit(f"{path} has recurrent layers: use mode 'single'")
    kw = dict(dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True)
    if cfg.quant == "nf4":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                                                       bnb_4bit_use_double_quant=True)
    if device != "cpu":
        kw["device_map"] = device_map or {"": 0}
    model = AutoModel.from_pretrained(path, **kw)
    return trim(model, keep)


def trim(model, keep):
    model = getattr(model, "language_model", model)      # text part of a multimodal model
    model.layers = model.layers[:keep]
    model.config.num_hidden_layers = keep
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = list(model.config.layer_types)[:keep]
    model.config.use_cache = False
    model.requires_grad_(False)
    return model


def build_reader(backbone, cfg):
    import torch
    from torch import nn

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            n, d = len(backbone.layers), backbone.config.hidden_size
            self.depths = sorted({max(1, round(n * (i + 1) / cfg.depths)) for i in range(cfg.depths)})
            self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(2 * len(self.depths)))
            width = 2 * len(self.depths) * d
            self.plain, self.centred = nn.Linear(width, K), nn.Linear(width, K)
            for h in (self.plain, self.centred):
                nn.init.zeros_(h.weight)
                nn.init.zeros_(h.bias)

        def features(self, batch, spans):
            hs = self.backbone(**batch, output_hidden_states=True, use_cache=False).hidden_states
            out = []
            for i, depth in enumerate(self.depths):
                h = hs[depth].to(self.plain.weight.device).float()      # a big model may span two cards
                last = torch.stack([h[b, e] for b, _, _, e in spans])
                mean = torch.stack([h[b, s:t].mean(0) for b, s, t, _ in spans])
                out += [self.norms[2 * i](last), self.norms[2 * i + 1](mean)]
            return torch.cat(out, -1) / math.sqrt(len(out))

        def forward(self, batch, spans, group):
            z = self.features(batch, spans)
            size = torch.bincount(group)
            mean = torch.zeros(len(size), z.shape[1], device=z.device, dtype=z.dtype).index_add_(0, group, z) / size[:, None]
            k = size[group].float()
            c = (z - mean[group]) * torch.sqrt(k / (k - 1).clamp(min=1))[:, None]     # same spread for every group size
            return self.plain(z), self.centred(c), k > 1

    add_lora(backbone.layers, cfg.rank, cfg.alpha, cfg.dropout)
    r = Reader()
    dev = next(backbone.parameters()).device
    for m in (r.norms, r.plain, r.centred):
        m.to(dev, torch.float32)
    return r


def check_joint(model, tokens):
    """The mask must do what it says: a later answer changes an earlier one in its group, and never another group."""
    import torch

    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            dev = str(next(model.parameters()).device)
            feats = [model.features(*collate(tokens, p, True, dev)[1:3]) for p in ([[0, 1], [2]], [[0, 2], [2]], [[0, 1], [1]])]
        inside = (feats[0][0] - feats[1][0]).abs().max().item()
        across = (feats[0][0] - feats[2][0]).abs().max().item()
        if not (inside > 1e-4 and across < max(1e-2, 0.2 * inside)):
            raise RuntimeError(f"this transformers version ignores the group mask (inside {inside:.2g}, across {across:.2g})")
    finally:
        model.train(was)


def trainable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def save_adapter(model, folder, cfg, **extra):
    from safetensors.torch import save_file

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file({n: p.detach().contiguous().cpu() for n, p in trainable(model).items()}, str(folder / "adapter.safetensors"))
    (folder / "meta.json").write_text(json.dumps({"config": dataclasses.asdict(cfg), "labels": LABELS, "depths": model.depths, **extra}, indent=1))


def load_adapter(model, folder):
    import torch
    from safetensors.torch import load_file

    meta = json.loads((Path(folder) / "meta.json").read_text())
    assert meta["labels"] == LABELS and meta["depths"] == model.depths, "adapter was made for other labels or depths"
    state, own = load_file(str(Path(folder) / "adapter.safetensors")), trainable(model)
    assert set(state) == set(own), "adapter does not fit this model"
    with torch.no_grad():
        for n, p in own.items():
            p.copy_(state[n].to(p.device, p.dtype))


# ---------------------------------------------------------------- training

def epoch_rows(y, cfg, stage, rng):
    """Rows for one epoch: everything in stage 2, at most stage1_per_model of each model in stage 1."""
    if stage == 2:
        return np.arange(len(y))
    return np.sort(np.concatenate([rng.permutation(np.flatnonzero(y == c))[: cfg.stage1_per_model] for c in range(K)]))


def plan_packs(tokens, prompts, y, cfg, stage):
    """All packs of a stage, from the seed alone, so a resumed run continues with the same data."""
    epochs, packs, e = cfg.stage1_epochs if stage == 1 else cfg.stage2_epochs, [], 0
    while epochs > 1e-6:
        rng = np.random.RandomState(1000 * cfg.seed + 10 * stage + e)
        groups = []
        for _ in range(cfg.stage2_copies if stage == 2 else 1):
            groups += make_groups(prompts, rng, rows=epoch_rows(y, cfg, stage, rng), impostor=cfg.impostor)
        part = make_packs([groups[i] for i in rng.permutation(len(groups))], tokens.lengths, cfg.pack_tokens)
        packs += part[: max(1, int(len(part) * min(1.0, epochs)))]
        epochs, e = epochs - 1, e + 1
    return packs[: cfg.max_packs] if cfg.max_packs else packs


def train_stage(model, tokens, prompts, y, cfg, stage, folder, deadline=math.inf, save_every=600, log=say):
    """Train and save to `folder`. Returns False if the deadline came first; the next call resumes."""
    import torch
    from torch.nn import functional as F

    folder = Path(folder)
    state_file = folder / "resume.pt"
    dev = next(model.parameters()).device
    packs = plan_packs(tokens, prompts, y, cfg, stage)
    steps = max(1, math.ceil(len(packs) / cfg.accumulate))
    seen = np.bincount(np.concatenate([[r for g in p for r in g] for p in packs]).astype(int), minlength=len(y))
    count = np.bincount(y, seen, minlength=K)
    weight = torch.tensor(np.clip(count.sum() / (K * np.maximum(count, 1)), 0, 5), dtype=torch.float32, device=dev)
    params, rate = trainable(model), cfg.stage2_rate if stage == 2 else 1.0
    lora = [p for n, p in params.items() if n.endswith((".A", ".B"))]
    head = [p for n, p in params.items() if not n.endswith((".A", ".B"))]
    opt = torch.optim.AdamW([{"params": lora, "lr": cfg.lr * rate}, {"params": head, "lr": cfg.head_lr * rate}], weight_decay=cfg.weight_decay)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, steps - warm)))))
    start = 0
    if state_file.exists():
        load_adapter(model, folder / "partial")
        st = torch.load(state_file, map_location=dev, weights_only=True)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["pack"]
        log(f"  resuming at pack {start}/{len(packs)}")

    def checkpoint(done):
        save_adapter(model, folder / "partial", cfg)
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "pack": done}, state_file)

    model.train()
    torch.manual_seed(cfg.seed + start)
    t0 = saved = time.time()
    n_tok, avg, best, hits, seen_rows, norm = 0, None, math.inf, 0, 0, 0.0
    for i in range(start, len(packs)):
        rows, batch, spans, group = collate(tokens, packs[i], cfg.mode == "joint", dev)
        target = torch.tensor(y[rows], device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            plain, centred, multi = model(batch, spans, group)
        loss = F.cross_entropy(plain.float(), target, weight, label_smoothing=cfg.smoothing)
        if multi.any():
            loss = loss + cfg.centred_loss * F.cross_entropy(centred.float()[multi], target[multi], weight, label_smoothing=cfg.smoothing)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is not finite at pack {i}")
        (loss / cfg.accumulate).backward()
        n_tok += batch["input_ids"].numel()
        hits += int((plain.argmax(1) == target).sum())
        seen_rows += len(rows)
        avg = loss.item() if avg is None else 0.98 * avg + 0.02 * loss.item()
        if i - start > 100:                                  # by then the running mean has forgotten its first value
            best = min(best, avg)
            if avg > best + 0.4:
                raise RuntimeError(f"diverging at pack {i}: loss {avg:.2f} after {best:.2f}; lower the learning rates")
        if (i + 1) % cfg.accumulate == 0 or i + 1 == len(packs):
            norm = float(torch.nn.utils.clip_grad_norm_(params.values(), 1.0))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            now = time.time()
            if (now > deadline or STOP["asked"]) and i + 1 < len(packs):
                checkpoint(i + 1)
                log(f"  stopping at pack {i + 1}/{len(packs)}; run the same command to continue")
                return False
            if now - saved > save_every:
                checkpoint(i + 1)
                saved = now
        if (i + 1) % max(1, len(packs) // 40) == 0:
            rate = n_tok / (time.time() - t0)
            log(f"  stage {stage} pack {i + 1}/{len(packs)} loss {avg:.3f} accuracy {hits / seen_rows:.3f} "
                f"gradient {norm:.2f} {rate:.0f} tokens/s, "
                f"{(len(packs) - i - 1) * (time.time() - t0) / (i + 1 - start) / 60:.0f} min left")
            hits = seen_rows = 0
    save_adapter(model, folder, cfg, packs=len(packs))
    state_file.unlink(missing_ok=True)
    return True


def predict(model, tokens, groups, cfg, autocast=True):
    """(plain, centred, multi) for every row that is in `groups`; rows in no group stay NaN."""
    import torch

    n = len(tokens.ids)
    plain, centred, multi = np.full((n, K), np.nan, np.float32), np.zeros((n, K), np.float32), np.zeros(n, bool)
    dev = next(model.parameters()).device
    model.eval()
    order = sorted(groups, key=lambda g: -sum(tokens.lengths[i] for i in g))       # similar lengths together
    with torch.no_grad():
        for pack in make_packs(order, tokens.lengths, cfg.pack_tokens):
            rows, batch, spans, group = collate(tokens, pack, cfg.mode == "joint", dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=autocast and dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)):
                a, b, m = model(batch, spans, group)
            plain[rows] = torch.log_softmax(a.float(), -1).cpu().numpy()
            centred[rows] = torch.log_softmax(b.float(), -1).cpu().numpy()
            multi[rows] = m.cpu().numpy()
    if not np.isfinite(plain[[r for g in groups for r in g]]).all():
        raise RuntimeError("the reader returned non-finite scores")
    return plain, centred, multi


def combine(plain, centred, multi, weight):
    """Plain head, plus the centred head where the passage had company."""
    z = np.where(multi[:, None], (1 - weight) * plain + weight * centred, plain)
    return z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True)


# ---------------------------------------------------------------- commands

def tokenizer_for(cfg, base=None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(base or cfg.base)


def make_tokens(tokenizer, texts, cfg):
    if cfg.layout == "cluster":
        from .bicluster import ClusterTokens, layout_for
        return ClusterTokens(tokenizer, texts, layout_for(tokenizer), cfg)
    return Tokens(tokenizer, texts, cfg)


def new_reader(cfg, device, base=None, dtype=None, train=True, device_map=None, depths=None):
    backbone = load_backbone(cfg, device, base, dtype, device_map)
    if cfg.layout == "cluster":
        from .bicluster import build, depths_for
        model = build(backbone, cfg, {"layers": depths or depths_for(len(backbone.layers)), "block_scale": 0.25})
    else:
        model = build_reader(backbone, cfg)
    if train and device != "cpu" and cfg.checkpointing:
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.backbone.enable_input_require_grads()
    return model


def run(cfg, train_csv, pool_file, out, device, base=None, max_seconds=math.inf, folds=5, only_folds=None, final=True, log=say):
    import pandas as pd

    t0, out = time.time(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    deadline = t0 + max_seconds
    d = pd.read_csv(train_csv)
    y, prompts, ids = encode(d.model), d.prompt_id.to_numpy(str), d.id.to_numpy(str)
    fold = prompt_folds(prompts, folds)
    tok = tokenizer_for(cfg, base)
    host = make_tokens(tok, d.text, cfg)
    model = new_reader(cfg, device, base)
    if cfg.mode == "joint":
        check_joint(model, host)
    fresh = {n: p.detach().cpu().clone() for n, p in trainable(model).items()}
    log(f"{cfg.base}: {len(model.backbone.layers)} layers, {sum(p.numel() for p in fresh.values()) / 1e6:.0f}M trainable, {time.time() - t0:.0f} s to load")
    stage1 = out / "stage1"
    if pool_file and not (stage1 / "meta.json").exists():
        p = pd.read_parquet(pool_file, columns=["text", "model", "prompt_group"])
        assert not set(p.text) & set(d.text), "the pool contains training passages"
        rng = np.random.RandomState(cfg.seed)            # tokenise only what the epochs can use
        rows = np.sort(np.concatenate([rng.permutation(np.flatnonzero(p.model == m))[: math.ceil(cfg.stage1_per_model * max(1, cfg.stage1_epochs))]
                                       for m in LABELS]))
        p = p.iloc[rows].reset_index(drop=True)
        if not train_stage(model, make_tokens(tok, p.text, cfg), p.prompt_group.to_numpy(str), encode(p.model), cfg, 1, stage1, deadline, log=log):
            return False
        # The pool has no training prompts, so train.csv is unseen here: what the pool alone teaches.
        rows = virtual_tests(prompts, np.arange(len(y)), np.random.RandomState(3))
        groups = [[v[i] for i in g] for v in rows for g in group_passages(d.text.to_numpy(object)[v], max_size=cfg.max_group)]
        score = balanced_accuracy(y, combine(*predict(model, host, groups, cfg), cfg.centred_weight).argmax(1))
        log(f"after stage 1, on all of train.csv: {score:.4f}")
        write_result(out, stage1=round(score, 4))

    def reset():
        import torch
        if pool_file:
            load_adapter(model, stage1)
        else:
            with torch.no_grad():
                for n, q in trainable(model).items():
                    q.copy_(fresh[n].to(q.device))

    logp, cents, multis = np.full((len(y), K), np.nan, np.float32), np.zeros((len(y), K), np.float32), np.zeros(len(y), bool)
    chosen = list(range(folds)) if only_folds is None else list(only_folds)
    for f in chosen + ([-1] if final else []):
        folder = out / ("final" if f < 0 else f"fold{f}")
        rows = np.flatnonzero(fold != f)
        if not (folder / "meta.json").exists():
            reset()
            sub = type(host).__new__(type(host))
            sub.__dict__.update(host.__dict__, ids=[host.ids[i] for i in rows], lengths=[host.lengths[i] for i in rows])
            log(f"{folder.name}: {len(rows)} passages")
            if not train_stage(model, sub, prompts[rows], y[rows], cfg, 2, folder, deadline, log=log):
                return False
        if f < 0:
            continue
        saved = folder / "oof.npz"
        if not saved.exists():
            load_adapter(model, folder)
            va = np.flatnonzero(fold == f)
            groups = [[rows[i] for i in g] for rows in virtual_tests(prompts, va, np.random.RandomState(7 + f))
                      for g in group_passages(d.text.to_numpy(object)[rows], max_size=cfg.max_group)]
            a, b, m = predict(model, host, groups, cfg)
            np.savez(saved, rows=va, plain=a[va], centred=b[va], multi=m[va])
        z = np.load(saved)
        logp[z["rows"]], cents[z["rows"]], multis[z["rows"]] = z["plain"], z["centred"], z["multi"]
        va = z["rows"]
        log(f"fold {f}: plain {balanced_accuracy(y[va], logp[va].argmax(1)):.4f}, with centred head "
            f"{balanced_accuracy(y[va], combine(logp[va], cents[va], multis[va], cfg.centred_weight).argmax(1)):.4f}")
    done = np.isfinite(logp).all(1)
    if done.all():
        full = combine(logp, cents, multis, cfg.centred_weight)
        np.savez_compressed(out / f"{cfg.name}.npz", ids=ids, logp=full.astype(np.float32), folds=fold)
        low, high = bootstrap_ci(y, full.argmax(1), prompts)
        log(f"all folds: {balanced_accuracy(y, full.argmax(1)):.4f} -> {out / (cfg.name + '.npz')}")
        write_result(out, oof=round(balanced_accuracy(y, full.argmax(1)), 4), ci95=[round(low, 4), round(high, 4)],
                     by_fold=[round(balanced_accuracy(y[fold == f], full[fold == f].argmax(1)), 4) for f in range(folds)])
    return True


def write_result(out, **values):
    """Merge values into OUT/result.json, the one-line summary of a run."""
    path = Path(out) / "result.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **values}) + "\n")


def verify(folder, train_csv, device, base=None, quant="nf4", dtype="float16", log=say):
    """Score fold 0 again the way Kaggle's T4 cards will run it (4 bits, fp16) and compare with the saved scores."""
    import pandas as pd
    import torch

    folder = Path(folder)
    cfg = Config(**json.loads((folder / "fold0" / "meta.json").read_text())["config"])
    cfg.quant = quant
    d = pd.read_csv(train_csv)
    y, z = encode(d.model), np.load(folder / "fold0" / "oof.npz")
    va = z["rows"]
    model = new_reader(cfg, device, base, getattr(torch, dtype), train=False)
    load_adapter(model, folder / "fold0")
    groups = [[rows[i] for i in g] for rows in virtual_tests(d.prompt_id.to_numpy(str), va, np.random.RandomState(7))
              for g in group_passages(d.text.to_numpy(object)[rows], max_size=cfg.max_group)]
    now = combine(*(v[va] for v in predict(model, make_tokens(tokenizer_for(cfg, base), d.text, cfg), groups, cfg, autocast=False)), cfg.centred_weight)
    old = combine(z["plain"], z["centred"], z["multi"], cfg.centred_weight)
    res = {"saved": round(balanced_accuracy(y[va], old.argmax(1)), 4), f"{quant}_{dtype}": round(balanced_accuracy(y[va], now.argmax(1)), 4),
           "same_label": round(float((old.argmax(1) == now.argmax(1)).mean()), 4)}
    log(json.dumps(res))
    write_result(folder, verify=res)


def bench(cfg, device, base=None, steps=12):
    """Measured training speed on random tokens, and what it means for the whole run."""
    import torch

    model = new_reader(cfg, device, base)
    rng = np.random.RandomState(0)

    class Fake(Tokens):
        def __init__(self):
            self.head, self.open, self.close, self.pad = [5] * 18, [[6] * 6] * cfg.max_group, [7], 0
            self.ids = [rng.randint(100, 5000, 130).tolist() for _ in range(200)]
            self.lengths = [155] * 200

    tokens = Fake()
    packs = make_packs(make_groups(np.repeat(np.arange(50), 4), rng), tokens.lengths, cfg.pack_tokens)
    model.train()
    opt = torch.optim.AdamW(trainable(model).values(), lr=1e-5)
    n = t0 = 0
    for i in range(steps + 2):
        if i == 2:                                       # the first passes include compilation and allocation
            n, t0 = 0, time.time()
        rows, batch, spans, group = collate(tokens, packs[i % len(packs)], cfg.mode == "joint", device)
        a, b, _ = model(batch, spans, group)
        (a.square().mean() + b.square().mean() + (a[:, 0] + b[:, 0]).mean()).backward()
        opt.step()
        opt.zero_grad()
        if device != "cpu":
            torch.cuda.synchronize()
        n += batch["input_ids"].numel()
    rate = n / (time.time() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device != "cpu" else float("nan")
    out = {"tokens_per_s": round(rate), "peak_gib": round(peak, 1), **hours(cfg, rate)}
    print(json.dumps(out, indent=1))
    return out


def hours(cfg, rate, pool_sizes=None, host=2699, folds=5):
    n1 = sum(min(cfg.stage1_per_model, s) for s in pool_sizes) if pool_sizes else 17 * cfg.stage1_per_model
    t1 = n1 * cfg.stage1_epochs * TOKENS_PER_PASSAGE / rate / 3600
    per = host * cfg.stage2_epochs * TOKENS_PER_PASSAGE / rate / 3600
    return {"stage1_h": round(t1, 1), "folds_h": round(per * (folds - 1), 1), "final_h": round(per, 1),
            "total_h": round(t1 + per * folds, 1)}


def estimate():
    """Rough memory and time per preset; see MACHINES for where the speeds come from."""
    rows = []
    for name, cfg in PRESETS.items():
        if name == "tiny":
            continue
        machine = "dgx-spark" if name.startswith("spark") else "rtx5070ti"
        flops, room = MACHINES[machine]
        params = cfg.params_b * cfg.keep_layers * 1e9
        nf4 = cfg.quant == "nf4"
        weights = params * (0.56 if nf4 else 2.0) / 2**30
        layers = 40 * cfg.keep_layers
        lora = 2 * cfg.rank * 7 * 2.0 * cfg.hidden * layers       # about 7 linear layers per block, mean width 2 x hidden
        train = lora * (4 + 8) / 2**30                                            # float32 weights + Adam moments
        acts = cfg.pack_tokens * cfg.hidden * 2 * (layers + 14 if cfg.checkpointing else 25 * layers) / 2**30 + 1.0
        rate = flops * (0.6 if nf4 else 1.0) / (6 * params)
        rows.append({"preset": name, "machine": machine, "base": cfg.base, "memory_gib": round(weights + train + acts, 1), "fits_gib": room,
                     "tokens_per_s": round(rate), **hours(cfg, rate, POOL_ROWS), "kaggle_t4_inference_min":
                     round(4000 * TOKENS_PER_PASSAGE / (MACHINES["kaggle-t4"][0] * 0.6 / (2 * params)) / 60)})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["estimate", "bench", "run", "verify"])
    p.add_argument("--preset", choices=list(PRESETS), default="5070ti")
    p.add_argument("--train")
    p.add_argument("--pool", help="parquet from solvers.llm_id.pool; without it only stage 2 runs")
    p.add_argument("--out")
    p.add_argument("--base", help="local folder of the base model (default: download from Hugging Face)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--max-seconds", type=float, default=math.inf)
    p.add_argument("--memory-gb", type=float, default=0, help="hard cap on GPU memory for this process")
    p.add_argument("--only-folds", type=int, nargs="*")
    p.add_argument("--no-final", action="store_true")
    p.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE", help="override any Config field")
    a = p.parse_args(argv)
    if a.cmd == "estimate":
        for r in estimate():
            print(json.dumps(r))
        return
    cfg = dataclasses.replace(PRESETS[a.preset])
    for item in a.set:
        k, v = item.split("=", 1)
        kind = type(getattr(cfg, k))
        setattr(cfg, k, v.lower() in ("1", "true", "yes") if kind is bool else kind(v))
    if a.memory_gb and a.device == "cuda":
        import torch
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.memory_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if a.cmd == "verify":
        verify(a.out, a.train, a.device, a.base)
        return
    if a.cmd == "bench":
        bench(cfg, a.device, a.base)
        return
    if not (a.train and a.out):
        p.error("run needs --train and --out")
    stop_on_sigterm()
    ok = run(cfg, a.train, a.pool, a.out, a.device, a.base, a.max_seconds, only_folds=a.only_folds, final=not a.no_final)
    raise SystemExit(0 if ok else 3)


if __name__ == "__main__":
    main()
