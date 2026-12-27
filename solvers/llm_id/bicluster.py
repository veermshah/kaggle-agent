"""Run the published "bi-cluster" readers (stupidxie/ntl-v24-assets, CC0) with our own reader's machinery.

The files hold a LoRA, sixteen norms, two heads and a meta.json, but no code. The layout was worked out in public by omerfarukmerey
(Kaggle notebooks "0.764 | Bi-Cluster Readers from Public Weights" and "0.773 | Four Bi-Cluster Readers"); this is our own version:

  header, then for each answer to one prompt: [Response i], the passage, [/Response]<eos>, all in one sequence;
  every token sees the whole cluster (no causal mask) and positions run through it;
  a passage is its <eos> state and its mean state at eight depths, each through its own norm, ordered [eos..., mean...] and scaled;
  `plain` reads that vector, `centered` reads it minus the cluster mean, times sqrt(k / (k - 1)).

A wrong forward pass here does not crash, it only scores worse. So `check` reads passages of train.csv, which the readers were trained
on, once properly and once with each of MISTAKES, and `judge` compares the losses. Scores on train.csv mean nothing else.

  python -m solvers.llm_id.bicluster check --reader DIR --base DIR --train train.csv
  python -m solvers.llm_id.bicluster read --reader DIR --base DIR --texts passages.parquet --out scores.npz   (our own readers too)
  python -m solvers.llm_id.bicluster soup --reader FOLD0 FOLD1 ... --out DIR   (average our own adapters)
  python -m solvers.llm_id.bicluster continue --reader DIR --base DIR --pool pool.parquet --train train.csv --out DIR
"""
import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np

from . import reader
from .labels import K, LABELS, encode
from .reader import Config, say

EXPECT = {"pool_mode": "eos_mean", "is_bidirectional": True, "cluster_cross_attn": True, "bessel_center": True, "l2_last": True}
CENTRED_WEIGHT = 0.15             # the centred head's share in the authors' published pipeline spec
MISTAKES = ("causal mask", "passages apart", "positions restart", "blocks interleaved", "last token, not <eos>")
MAX_ANSWERS = 8
HEADER = "Instruct: Compare the responses to the same prompt and identify the language model that generated each response.\n"


def layout_for(tokenizer):
    """The fixed pieces as token ids, for training in their layout; equal to the ids in their meta.json files."""
    enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]
    return {"header_ids": enc(HEADER), "open_ids_list": [enc(f"\n[Response {i + 1}]\n") for i in range(MAX_ANSWERS)],
            "close_ids": enc("\n[/Response]") + [tokenizer.eos_token_id]}


def depths_for(n):
    """Hidden states read: the published choice for 40 layers, stretched to other sizes."""
    return sorted({max(1, round(n * d / 40)) for d in (4, 8, 12, 16, 22, 28, 34, 40)})


class ClusterTokens(reader.Tokens):
    """Their fixed pieces come as token ids from meta.json, so only the passages are tokenised here."""

    def __init__(self, tokenizer, texts, meta, cfg):
        self.head, self.open, self.close = meta["header_ids"], meta["open_ids_list"], meta["close_ids"]
        self.pad = tokenizer.pad_token_id or 0
        self.ids = [tokenizer(str(t), add_special_tokens=False)["input_ids"][: cfg.max_passage_tokens] or self.close[-1:] for t in texts]
        self.lengths = [len(self.head) + len(self.open[0]) + len(i) + len(self.close) for i in self.ids]

    def group(self, rows):
        ids, spans = list(self.head), []
        for j, r in enumerate(rows):
            ids += self.open[j]
            s = len(ids)
            ids += self.ids[r]
            e = len(ids)
            ids += self.close
            spans.append((s, e, len(ids) - 1))
        return ids, spans


def build(backbone, cfg, meta):
    """Our Reader's interface (features, plain, centred) around their layout; also what continued training starts from."""
    import torch
    from torch import nn

    class ClusterReader(nn.Module):
        def __init__(self):
            super().__init__()
            d = backbone.config.hidden_size
            self.backbone, self.depths, self.scale, self.interleave = backbone, list(meta["layers"]), meta["block_scale"], False
            self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(2 * len(self.depths)))       # eos norms, then mean norms
            self.plain, self.centred = (nn.Linear(2 * len(self.depths) * d, K) for _ in range(2))
            for h in (self.plain, self.centred):
                nn.init.zeros_(h.weight)
                nn.init.zeros_(h.bias)
            self.drop = nn.Dropout(cfg.head_dropout)

        def features(self, batch, spans):
            hs = self.backbone(**batch, output_hidden_states=True, use_cache=False).hidden_states
            eos, mean, n = [], [], len(self.depths)
            for i, depth in enumerate(self.depths):
                h = hs[depth].to(self.plain.weight.device).float()
                eos.append(self.norms[i](torch.stack([h[b, x] for b, _, _, x in spans])))
                mean.append(self.norms[n + i](torch.stack([h[b, s:e].mean(0) for b, s, e, _ in spans])))
            blocks = [v for pair in zip(eos, mean) for v in pair] if self.interleave else eos + mean
            return torch.cat(blocks, -1) * self.scale

        def forward(self, batch, spans, group):
            z = self.features(batch, spans)
            k = torch.bincount(group)[group].float()[:, None]
            total = torch.zeros(int(group.max()) + 1, z.shape[1], device=z.device, dtype=z.dtype).index_add_(0, group, z)
            c = (z - total[group] / k) * torch.sqrt(k / (k - 1).clamp(min=1))
            return self.plain(self.drop(z)), self.centred(self.drop(c)), k[:, 0] > 1

    if backbone.config.num_hidden_layers < meta["layers"][-1]:
        raise ValueError(f"the base model has {backbone.config.num_hidden_layers} layers, the reader needs {meta['layers'][-1]}")
    reader.add_lora(backbone.layers, cfg.rank, cfg.alpha, cfg.dropout)
    model = ClusterReader()
    dev = next(backbone.parameters()).device
    for m in (model.norms, model.plain, model.centred):
        m.to(dev, torch.float32)
    return model


def _fill(model, folder, labels):
    """Copy the published weights in; every tensor of theirs and every tensor of ours must be used exactly once."""
    import torch
    from safetensors.torch import load_file

    own, n = reader.trainable(model), len(model.depths)
    state = {}
    for k, v in load_file(str(folder / "adapter" / "adapter_model.safetensors")).items():
        name, part = k.split(".lora_")
        state[f"backbone.{name[name.index('layers.'):]}.{part[0]}"] = v
    for k, v in load_file(str(folder / "heads.safetensors")).items():
        head, *rest = k.split(".")
        if head in ("plain", "centered"):
            state[f"{'plain' if head == 'plain' else 'centred'}.{rest[0]}"] = v[[labels.index(name) for name in LABELS]]
        else:
            state[f"norms.{int(rest[0]) + (n if head == 'mean_norms' else 0)}.{rest[1]}"] = v
    odd = sorted(set(state) ^ set(own)) + [k for k in state if k in own and state[k].shape != own[k].shape]
    if odd:
        raise ValueError(f"the checkpoint does not fit this base model: {len(odd)} tensors, such as {odd[:3]}")
    with torch.no_grad():
        for k, p in own.items():
            p.copy_(state[k].to(p.device, p.dtype))


def merge_lora(model):
    """Fold the LoRA into unquantised weights: the same scores, one matrix product less per layer."""
    import torch
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if hasattr(child, "A") and hasattr(child, "base"):
                with torch.no_grad():
                    w = child.base.weight
                    w.add_((child.B.float() @ child.A.float() * child.scale).to(w.dtype))
                setattr(module, name, child.base)


def load(folder, texts, device, base=None, backbone=None, tokenizer=None, quant="none", dtype=None, device_map=None, merge=False,
         pack_tokens=2048):
    """(model, tokens of `texts`, config) of a published reader; reader.predict and reader.combine take it from there."""
    folder = Path(folder)
    info = json.loads((folder / "meta.json").read_text())
    meta, peft = info["cfg"], json.loads((folder / "adapter" / "adapter_config.json").read_text())
    for k, v in {**EXPECT, "r": peft["r"], "alpha": peft["lora_alpha"]}.items():
        if meta[k] != v:
            raise ValueError(f"{folder.name}: {k} is {meta[k]!r}, this loader only knows {v!r}")
    if peft.get("use_rslora") or peft.get("use_dora"):
        raise ValueError("only plain LoRA is supported")
    if sorted(info["labels"]) != sorted(LABELS):
        raise ValueError("the reader knows other models than this competition")
    cfg = Config(name=folder.name, base=str(base or meta.get("model_dir")), quant=quant, rank=meta["r"], alpha=meta["alpha"], dropout=0.0, layout="cluster",
                 max_passage_tokens=meta["max_pass_len"], max_group=meta["max_cluster_k"], pack_tokens=pack_tokens, centred_weight=CENTRED_WEIGHT)
    if tokenizer is None:
        tokenizer = reader.tokenizer_for(cfg, base)
        for k, got in layout_for(tokenizer).items():
            if got != meta[k]:
                raise ValueError(f"this tokenizer gives other {k} than theirs: {got} against {meta[k]}")
    tokens = ClusterTokens(tokenizer, texts, meta, cfg)
    if backbone is None:
        backbone = reader.load_backbone(cfg, device, base, dtype, device_map)
    model = build(reader.trim(backbone, meta["layers"][-1]), cfg, meta)
    _fill(model, folder, info["labels"])
    if merge:
        merge_lora(model)
    model.eval()
    return model, tokens, cfg


def load_ours(folder, texts, device, base=None, quant="none", dtype=None, device_map=None, merge=False, pack_tokens=2048):
    """The same three things for an adapter that solvers.llm_id.reader trained, so both kinds can be read alike."""
    meta = json.loads((Path(folder) / "meta.json").read_text())
    cfg = Config(**meta["config"])
    cfg.quant, cfg.pack_tokens = quant, pack_tokens
    model = reader.new_reader(cfg, device, base, dtype, train=False, device_map=device_map, depths=meta["depths"])
    reader.load_adapter(model, folder)
    if merge:
        merge_lora(model)
    model.eval()
    return model, reader.make_tokens(reader.tokenizer_for(cfg, base), texts, cfg), cfg


@contextlib.contextmanager
def mistake(name, model, tokens):
    """Read in a wrong way on purpose, to see that the check notices."""
    import torch
    real = reader.collate

    def collate(tok, pack, joint, device="cpu"):
        rows, batch, spans, group = real(tok, pack, joint, device)
        n = batch["input_ids"].shape[1]
        starts = [s for _, s, _, _ in spans]
        part = torch.bucketize(torch.arange(n, device=device), torch.tensor(starts, device=device), right=True)     # passage each token is in
        if name == "causal mask":
            batch["attention_mask"] = batch["attention_mask"] & torch.ones(n, n, dtype=torch.bool, device=device).tril()
        elif name == "passages apart":
            batch["attention_mask"] = batch["attention_mask"] & (part[:, None] == part[None])
        elif name == "positions restart":
            batch["position_ids"] = (torch.arange(n, device=device) - torch.tensor([0] + starts, device=device)[part])[None]
        elif name.startswith("last token"):
            spans = [(b, s, e, e - 1) for b, s, e, _ in spans]
        return rows, batch, spans, group

    reader.collate, model.interleave = collate, name == "blocks interleaved"
    try:
        yield
    finally:
        reader.collate, model.interleave = real, False


def judge(losses, z=2.0):
    """Refuse a reader by its losses per passage. Every mistake must lose by more than chance (z standard errors of the paired difference).
    Reading one token before the <eos> is the exception: without a causal mask both have seen everything, so a tie says nothing there
    (Gemma: 0.515 against 0.528, in the layout its public notebook uses too), and only a clear win of the mistake counts."""
    for name, loss in losses.items():
        if name == "proper":
            continue
        d = loss - losses["proper"]
        gap, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        if gap < -z * se or (gap <= z * se and not name.startswith("last token")):
            raise RuntimeError(f"do not trust this reader: with the mistake {name!r} its loss changes by only {gap:+.4f} (standard error {se:.4f})")


def check(model, tokens, groups, y, cfg, log=say):
    """Accuracy and loss on passages the reader was trained on: read properly, then with each mistake."""
    reader.check_joint(model, tokens)
    rows = np.array([r for g in groups for r in g])
    out, losses = {}, {}
    for name in ("proper", *MISTAKES):
        with mistake(name, model, tokens):
            plain, centred, multi = reader.predict(model, tokens, groups, cfg)
        z = reader.combine(plain, centred, multi, cfg.centred_weight)
        losses[name] = -z[rows, y[rows]]
        out[name] = {"accuracy": round(float((z[rows].argmax(1) == y[rows]).mean()), 4), "plain": round(float((plain[rows].argmax(1) == y[rows]).mean()), 4),
                     "loss": round(float(losses[name].mean()), 4)}
        log(f"  {name:24s} {out[name]}")
    judge(losses)
    return out


def rehearsal(pool, train, copies, per_model, seed=0):
    """Pool passages, at most per_model of each model, plus `copies` of every training passage so the host's style is not unlearned."""
    import pandas as pd
    p = pool.sample(frac=1, random_state=seed).groupby("model").head(per_model)[["text", "model", "prompt_group"]]
    t = [pd.DataFrame({"text": train.text, "model": train.model, "prompt_group": f"train{c}:" + train.prompt_id.astype(str)}) for c in range(copies)]
    return pd.concat([p, *t], ignore_index=True)


def continue_training(folder, base, pool, train, out, device, seconds, per_model, copies, lr, head_lr, dtype=None, **kw):
    """Train a published reader further. It has seen all of train.csv, so only passages outside train.csv can score the result."""
    d = rehearsal(pool, train, copies, per_model)
    model, tokens, cfg = load(folder, d.text, device, base, dtype=dtype, **kw)
    cfg.lr, cfg.head_lr, cfg.stage1_per_model = lr, head_lr, len(d)
    cfg.head_dropout = model.drop.p = 0.25
    cfg.weight_decay, cfg.centred_loss, cfg.impostor = 0.05, 0.5, 0.05
    say(f"{cfg.name}: {len(d)} passages, {sum(tokens.lengths) / 1e6:.1f}M tokens")
    return reader.train_stage(model, tokens, d.prompt_group.to_numpy(str), encode(d.model), cfg, 1, out, time.time() + seconds)


def soup(folders, out):
    """Average the trained tensors of several of our adapters. It needs runs that share a starting point, such as the folds after one
    stage 1. Fold adapters saw most of train.csv, so only passages outside it can score the result."""
    import torch
    from safetensors.torch import load_file, save_file

    metas = [json.loads((Path(f) / "meta.json").read_text()) for f in folders]
    for m in metas[1:]:
        odd = [k for k in ("depths", "labels") if m[k] != metas[0][k]] + [k for k in ("base", "rank", "alpha", "layout") if m["config"][k] != metas[0]["config"][k]]
        if odd:
            raise ValueError(f"these adapters cannot be averaged, they differ in {odd}")
    total = {}
    for f in folders:
        state = load_file(str(Path(f) / "adapter.safetensors"))
        if total and set(state) != set(total):
            raise ValueError(f"{f} holds other tensors than {folders[0]}")
        for k, v in state.items():
            total[k] = total.get(k, 0) + v.to(torch.float64) / len(folders)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(torch.float32).contiguous() for k, v in total.items()}, str(out / "adapter.safetensors"))
    (out / "meta.json").write_text(json.dumps({**metas[0], "soup": [str(f) for f in folders]}, indent=1))


def main(argv=None):
    import pandas as pd
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["check", "read", "continue", "soup"])
    p.add_argument("--reader", required=True, nargs="+", help="one folder; several for soup")
    p.add_argument("--base")
    p.add_argument("--train", help="train.csv, for check")
    p.add_argument("--texts", help="parquet with text and group columns, for read; rows with one group are read together")
    p.add_argument("--out")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--quant", choices=["none", "nf4"], default="none")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--pack-tokens", type=int, default=2048)
    p.add_argument("--pool", help="parquet with text, model and prompt_group, for continue")
    p.add_argument("--per-model", type=int, default=5000)
    p.add_argument("--copies", type=int, default=2, help="of train.csv among the pool passages")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head-lr", type=float, default=6e-5)
    p.add_argument("--max-seconds", type=float, default=float("inf"))
    p.add_argument("--prompts", type=int, default=40, help="training prompts used by check")
    a = p.parse_args(argv)
    if a.cmd == "soup":
        return soup(a.reader, a.out)
    if len(a.reader) > 1 or not a.base:
        p.error(f"{a.cmd} takes one --reader and needs --base")
    a.reader = a.reader[0]
    if a.cmd == "continue":
        reader.stop_on_sigterm()
        done = continue_training(a.reader, a.base, pd.read_parquet(a.pool), pd.read_csv(a.train), a.out, a.device, a.max_seconds, a.per_model,
                                 a.copies, a.lr, a.head_lr, getattr(torch, a.dtype), pack_tokens=a.pack_tokens)
        raise SystemExit(0 if done else 3)
    if a.cmd == "check":
        d = pd.read_csv(a.train)
        d = d[d.prompt_id.isin(sorted(d.prompt_id.unique())[: a.prompts])].reset_index(drop=True)
        rng = np.random.RandomState(0)
        groups = [g for g in reader.make_groups(d.prompt_id.to_numpy(str), rng) if len(g) > 1]
    else:
        d = pd.read_parquet(a.texts)
        groups = [list(map(int, v)) for v in d.groupby("group", sort=False).indices.values()]
    t0 = time.time()
    ours = "config" in json.loads((Path(a.reader) / "meta.json").read_text())
    model, tokens, cfg = (load_ours if ours else load)(a.reader, d.text, a.device, a.base, quant=a.quant,
                                                       dtype=getattr(torch, a.dtype), merge=a.quant == "none", pack_tokens=a.pack_tokens)
    say(f"{cfg.name}: loaded in {time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 2**30 if a.device == 'cuda' else 0:.1f} GiB")
    t0 = time.time()
    if a.cmd == "check":
        res = check(model, tokens, groups, encode(d.model), cfg)
    else:
        plain, centred, multi = reader.predict(model, tokens, groups, cfg)
        np.savez_compressed(a.out, plain=plain, centred=centred, multi=multi, weight=cfg.centred_weight, labels=np.array(LABELS))
        res = {"passages": len(d), "seconds": round(time.time() - t0), "tokens_per_s": round(sum(map(len, tokens.ids)) / (time.time() - t0))}
    say(json.dumps({"reader": cfg.name, **res}))
    if a.cmd == "check" and a.out:
        Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
