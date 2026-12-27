"""The loader for the published bi-cluster readers, against a forward pass written separately and the slow way."""
import json

import numpy as np
import pytest

from solvers.llm_id.labels import K, LABELS
from tests.test_llm_id import WordTokenizer

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")
F = torch.nn.functional

LAYERS, R, ALPHA = [2, 3], 4, 8
CFG = {"layers": LAYERS, "max_pass_len": 30, "max_cluster_k": 4, "is_bidirectional": True, "cluster_cross_attn": True, "header_ids": [7, 8, 9],
       "open_ids_list": [[11, 20 + i] for i in range(8)], "close_ids": [12, 13, 1], "pool_mode": "eos_mean", "l2_last": True,
       "bessel_center": True, "block_scale": 0.25, "r": R, "alpha": ALPHA, "keep": 3}
TEXTS = ["the cat sat on a mat", "dogs run far and fast today", "rain falls", "one two three four five six seven", "blue sky", "a b c d e f"]
GROUPS = [[0, 1, 2], [3, 4], [5]]


SLIDING = ["sliding_attention", "full_attention", "sliding_attention"]


def backbone(family="qwen", layer_types=SLIDING):
    """Tiny random models. Gemma and OLMo get a window of 2 tokens, so a window that is still in force cannot go unnoticed."""
    torch.manual_seed(0)
    kw = dict(vocab_size=512, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              attn_implementation="sdpa")
    if family == "phi":
        return tf.Phi3Model(tf.Phi3Config(**kw, pad_token_id=0, eos_token_id=1, bos_token_id=1)).eval()
    window = dict(layer_types=list(layer_types), sliding_window=2, pad_token_id=0, eos_token_id=1)
    if family == "olmo":
        return tf.Olmo3Model(tf.Olmo3Config(**kw, **window)).eval()
    if family == "gemma":                                       # as in the 31B: full-attention layers have no v_proj and wider heads
        return tf.Gemma4TextModel(tf.Gemma4TextConfig(**kw, **window, head_dim=8, global_head_dim=16, num_global_key_value_heads=1,
                                                      attention_k_eq_v=True, hidden_size_per_layer_input=0)).eval()
    return tf.Qwen3Model(tf.Qwen3Config(**kw, head_dim=8)).eval()


def checkpoint(folder, model, prefix="base_model.model.", **changes):
    """Random weights in the layout of the published folders."""
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(1)
    lora = {}
    for name, m in model.layers.named_modules():
        if isinstance(m, torch.nn.Linear):
            lora[f"{prefix}layers.{name}.lora_A.weight"] = torch.randn(R, m.in_features, generator=g) * 0.1
            lora[f"{prefix}layers.{name}.lora_B.weight"] = torch.randn(m.out_features, R, generator=g) * 0.1
    d, n = 32, len(LAYERS)
    heads = {f"{h}.{p}": torch.randn(*s, generator=g) for h in ("plain", "centered") for p, s in (("weight", (K, 2 * n * d)), ("bias", (K,)))}
    for kind in ("eos_norms", "mean_norms"):
        for i in range(n):
            heads[f"{kind}.{i}.weight"], heads[f"{kind}.{i}.bias"] = 1 + 0.3 * torch.randn(d, generator=g), 0.3 * torch.randn(d, generator=g)
    (folder / "adapter").mkdir(parents=True)
    save_file(lora, str(folder / "adapter" / "adapter_model.safetensors"))
    save_file(heads, str(folder / "heads.safetensors"))
    (folder / "adapter" / "adapter_config.json").write_text(json.dumps({"r": R, "lora_alpha": ALPHA, "use_rslora": False, "use_dora": False}))
    (folder / "meta.json").write_text(json.dumps({"labels": sorted(LABELS), "cfg": {**CFG, **changes}, "fold": "final"}))
    return lora, heads


def slow_reference(model, lora, heads):
    """One cluster at a time, LoRA merged into the weights, states taken by hooks: shares no code with the solver."""
    mods = dict(model.named_modules())
    for k, A in lora.items():
        if ".lora_A." in k:
            mods[k.split("base_model.model.")[1].split(".lora_A")[0]].weight.data += lora[k.replace("lora_A", "lora_B")] @ A * (ALPHA / R)
    tok, plain, centred = WordTokenizer(), {}, {}
    for g in GROUPS:
        ids, where = list(CFG["header_ids"]), []
        for j, i in enumerate(g):
            ids += CFG["open_ids_list"][j]
            words = tok(TEXTS[i])["input_ids"]
            where.append((len(ids), len(ids) + len(words), len(ids) + len(words) + 2))
            ids += words + CFG["close_ids"]
        got = {}
        hooks = [model.layers[1].register_forward_hook(lambda m, a, o: got.update({2: (o[0] if isinstance(o, tuple) else o)[0]})),
                 model.norm.register_forward_hook(lambda m, a, o: got.update({3: o[0]}))]
        mask = torch.ones(1, 1, len(ids), len(ids), dtype=torch.bool)
        if getattr(model.config, "layer_types", None) and "sliding_attention" in model.config.layer_types:
            mask = {kind: mask for kind in set(SLIDING)}          # handed to each kind of layer, past transformers' mask functions
        with torch.no_grad():
            model(input_ids=torch.tensor([ids]), attention_mask=mask, use_cache=False)
        [h.remove() for h in hooks]
        z = []
        for s, e, x in where:
            eos = [F.layer_norm(got[d][x], (32,), heads[f"eos_norms.{i}.weight"], heads[f"eos_norms.{i}.bias"]) for i, d in enumerate(LAYERS)]
            mean = [F.layer_norm(got[d][s:e].mean(0), (32,), heads[f"mean_norms.{i}.weight"], heads[f"mean_norms.{i}.bias"]) for i, d in enumerate(LAYERS)]
            z.append(torch.cat(eos + mean) * 0.25)
        z = torch.stack(z)
        c = (z - z.mean(0)) * (len(g) / max(len(g) - 1, 1)) ** 0.5
        for n, i in enumerate(g):
            plain[i] = heads["plain.weight"] @ z[n] + heads["plain.bias"]
            centred[i] = heads["centered.weight"] @ c[n] + heads["centered.bias"]
    order = [sorted(LABELS).index(name) for name in LABELS]                      # the files list the models alphabetically
    return [torch.stack([v[i] for i in range(len(TEXTS))])[:, order].log_softmax(-1).numpy() for v in (plain, centred)]


@pytest.mark.parametrize("family,merge", [("qwen", False), ("qwen", True), ("phi", False), ("olmo", False), ("gemma", False), ("gemma", True)])
def test_published_reader_matches_a_separate_forward(tmp_path, family, merge):
    from solvers.llm_id import bicluster, reader
    lora, heads = checkpoint(tmp_path / "r", backbone(family))
    model, tokens, cfg = bicluster.load(tmp_path / "r", TEXTS, "cpu", backbone=backbone(family), tokenizer=WordTokenizer(), merge=merge)
    plain, centred, multi = reader.predict(model, tokens, GROUPS, cfg)
    a, b = slow_reference(backbone(family), lora, heads)
    assert multi.tolist() == [True] * 5 + [False]
    assert np.allclose(plain, a, atol=2e-4) and np.allclose(centred[:5], b[:5], atol=2e-4)
    reader.check_joint(model, tokens)


@pytest.mark.parametrize("family", ["olmo", "gemma"])
def test_our_mask_replaces_the_sliding_window(family):
    """Only sliding layers, window 2: without our mask the first token cannot see the last one, with it it must."""
    from solvers.llm_id import reader
    model = reader.trim(backbone(family, ["sliding_attention"] * 3), 3)
    ids = torch.arange(10, 30)[None]
    other = ids.clone()
    other[0, -1] = 99
    full = torch.ones(1, 1, 20, 20, dtype=torch.bool)
    halves = torch.block_diag(torch.ones(10, 10), torch.ones(10, 10)).bool()[None, None]

    def moved(mask):
        with torch.no_grad():
            a, b = (model(input_ids=i, attention_mask=mask, use_cache=False).last_hidden_state[0, 0] for i in (ids, other))
        return (a - b).abs().max().item()
    assert moved(None) == 0 and moved(halves) == 0 and moved(full) > 1e-4


def test_every_wrong_reading_changes_the_scores(tmp_path):
    """The comparison above must be able to fail: each known mistake moves the scores far beyond its tolerance."""
    from solvers.llm_id import bicluster, reader
    checkpoint(tmp_path / "r", backbone())
    model, tokens, cfg = bicluster.load(tmp_path / "r", TEXTS, "cpu", backbone=backbone(), tokenizer=WordTokenizer())
    right = reader.predict(model, tokens, GROUPS, cfg)[0]
    assert set(bicluster.MISTAKES) == {"causal mask", "passages apart", "positions restart", "blocks interleaved", "last token, not <eos>"}
    for name in bicluster.MISTAKES:
        with bicluster.mistake(name, model, tokens):
            wrong = reader.predict(model, tokens, GROUPS, cfg)[0]
        assert np.abs(wrong - right).max() > 0.02, name
    assert np.array_equal(reader.predict(model, tokens, GROUPS, cfg)[0], right)       # and leaves nothing behind


def test_the_check_tells_a_fault_from_a_near_tie():
    """Next-door tokens say almost the same without a causal mask, so that one mistake may tie; every other must lose clearly."""
    from solvers.llm_id import bicluster
    rng = np.random.RandomState(0)
    proper = rng.gamma(1, 0.5, 600)
    worse = {name: proper + 0.3 + rng.normal(0, 0.5, 600) for name in bicluster.MISTAKES}
    near = "last token, not <eos>"
    bicluster.judge({"proper": proper, **worse})
    bicluster.judge({"proper": proper, **worse, near: proper - 0.01 + rng.normal(0, 0.3, 600)})          # better, but only by luck
    with pytest.raises(RuntimeError, match="last token"):
        bicluster.judge({"proper": proper, **worse, near: proper - 0.1 + rng.normal(0, 0.3, 600)})       # clearly better: a real fault
    for name in set(bicluster.MISTAKES) - {near}:
        with pytest.raises(RuntimeError, match=name):
            bicluster.judge({"proper": proper, **worse, name: proper + 0.01 + rng.normal(0, 0.3, 600)})  # a tie is already a fault


def test_a_checkpoint_that_does_not_fit_is_refused(tmp_path):
    from solvers.llm_id import bicluster
    from safetensors.torch import load_file, save_file
    load = lambda f: bicluster.load(f, TEXTS, "cpu", backbone=backbone(), tokenizer=WordTokenizer())
    checkpoint(tmp_path / "a", backbone(), pool_mode="mean")
    with pytest.raises(ValueError, match="pool_mode"):
        load(tmp_path / "a")
    checkpoint(tmp_path / "b", backbone())
    path = tmp_path / "b" / "adapter" / "adapter_model.safetensors"
    state = load_file(str(path))
    state.pop(next(iter(state)))
    save_file(state, str(path))
    with pytest.raises(ValueError, match="does not fit"):
        load(tmp_path / "b")


def test_our_own_readers_are_read_the_same_way(tmp_path, monkeypatch):
    from solvers.llm_id import bicluster, reader
    cfg = reader.Config(quant="none", rank=4, alpha=8, depths=2, dropout=0.0)
    monkeypatch.setattr(reader, "load_backbone", lambda c, *a: reader.trim(backbone(), 2))
    monkeypatch.setattr(reader, "tokenizer_for", lambda *a: WordTokenizer())
    model = reader.new_reader(cfg, "cpu", train=False)
    for p in reader.trainable(model).values():
        p.data += 0.05 * torch.randn(p.shape, generator=torch.Generator().manual_seed(2))
    reader.save_adapter(model, tmp_path / "r", cfg)
    want = reader.predict(model, reader.Tokens(WordTokenizer(), TEXTS, cfg), GROUPS, cfg)[0]
    for merge in (False, True):
        again, tokens, c = bicluster.load_ours(tmp_path / "r", TEXTS, "cpu", merge=merge)
        assert np.allclose(reader.predict(again, tokens, GROUPS, c)[0], want, atol=2e-4)


def test_impostors_are_swapped_in_and_nobody_is_lost():
    from solvers.llm_id import reader
    prompts = np.repeat(np.arange(300), 4)
    groups = reader.make_groups(prompts, np.random.RandomState(0), impostor=0.2)
    mixed = np.mean([len(set(prompts[g])) > 1 for g in groups if len(g) > 1])
    assert sorted(i for g in groups for i in g) == list(range(1200)) and 0.12 < mixed < 0.28


def test_their_layout_trains_from_scratch_and_reloads(tmp_path, monkeypatch):
    import dataclasses
    from solvers.llm_id import bicluster, reader
    monkeypatch.setattr(reader, "load_backbone", lambda c, *a: reader.trim(backbone(), 3))
    monkeypatch.setattr(reader, "tokenizer_for", lambda *a: WordTokenizer())
    cfg = dataclasses.replace(reader.PRESETS["spark-cluster-qwen14b"], rank=4, alpha=8, pack_tokens=300, accumulate=1, lr=3e-3, head_lr=3e-2, stage2_rate=1.0,
                              head_dropout=0.0, stage2_epochs=8.0)
    y = np.arange(24) % 3
    texts = [f"{'red green blue'.split()[c]} word{i} text" for i, c in enumerate(y)]
    prompts, model = np.arange(24) // 3, reader.new_reader(cfg, "cpu")
    assert model.depths == bicluster.depths_for(3) and model.depths[-1] == 3
    tokens = reader.make_tokens(WordTokenizer(), texts, cfg)
    assert len(reader.plan_packs(tokens, prompts, y, cfg, 2)) > 8 and reader.train_stage(model, tokens, prompts, y, cfg, 2, tmp_path / "t", log=lambda *_: None)
    groups = [[i] for i in range(24)]
    got = reader.predict(model, tokens, groups, cfg)[0]
    assert (got.argmax(1) == y).mean() > 0.9
    again, tokens, c = bicluster.load_ours(tmp_path / "t", texts, "cpu")
    assert np.allclose(reader.predict(again, tokens, groups, c)[0], got, atol=1e-4)


def test_a_published_reader_can_be_trained_further_and_resumed(tmp_path, monkeypatch):
    import pandas as pd
    from solvers.llm_id import bicluster, reader
    checkpoint(tmp_path / "r", backbone())
    monkeypatch.setattr(reader, "load_backbone", lambda c, *a: reader.trim(backbone(), 3))
    pool = pd.DataFrame({"text": [f"word{i} common" for i in range(40)], "model": [LABELS[i % 4] for i in range(40)], "prompt_group": np.arange(40) // 4})
    train = pd.DataFrame({"text": TEXTS, "model": LABELS[:6], "prompt_id": [0, 0, 0, 1, 1, 1]})
    d = bicluster.rehearsal(pool, train, 2, 5)
    assert len(d) == 20 + 12 and d.prompt_group.nunique() >= 4 and (d.groupby("model").size() <= 5 + 2).all()
    go = lambda s: bicluster.continue_training(tmp_path / "r", None, pool, train, tmp_path / "out", "cpu", s, 5, 2, 1e-3, 1e-3,
                                               tokenizer=WordTokenizer(), pack_tokens=60)
    assert go(-1) is False and (tmp_path / "out" / "resume.pt").exists()
    assert go(1e9) is True
    first = reader.predict(*bicluster.load(tmp_path / "r", TEXTS, "cpu", tokenizer=WordTokenizer())[:2], GROUPS, reader.Config())[0]
    monkeypatch.setattr(reader, "tokenizer_for", lambda *a: WordTokenizer())
    model, tokens, cfg = bicluster.load_ours(tmp_path / "out", TEXTS, "cpu")
    assert cfg.layout == "cluster" and not np.allclose(reader.predict(model, tokens, GROUPS, cfg)[0], first, atol=1e-3)


@pytest.mark.parametrize("kind", ["published", "ours", "ours in their layout"])
def test_the_notebook_reads_every_kind_of_reader_in_its_own_layout(tmp_path, monkeypatch, kind):
    import dataclasses
    import pandas as pd
    from solvers.llm_id import bicluster, infer, reader
    monkeypatch.setattr(reader, "load_backbone", lambda c, *a: reader.trim(backbone(), 3))
    tokenizer = WordTokenizer()
    monkeypatch.setattr(reader, "tokenizer_for", lambda *a: tokenizer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pd.DataFrame({"id": range(6), "text": TEXTS}).to_csv(tmp_path / "test.csv", index=False)
    if kind == "published":
        monkeypatch.setattr(bicluster, "layout_for", lambda t: {k: CFG[k] for k in ("header_ids", "open_ids_list", "close_ids")})
        checkpoint(tmp_path / "r", backbone())
        model, tokens, cfg = bicluster.load(tmp_path / "r", TEXTS, "cpu")
    else:
        cfg = reader.Config(quant="none", rank=4, alpha=8, depths=2, dropout=0.0)
        if "their" in kind:
            cfg = dataclasses.replace(reader.PRESETS["spark-cluster-qwen14b"], rank=4, alpha=8)
        model = reader.new_reader(cfg, "cpu", train=False)
        g = torch.Generator().manual_seed(3)
        for p in reader.trainable(model).values():
            p.data += 0.1 * torch.randn(p.shape, generator=g)
        reader.save_adapter(model, tmp_path / "r", cfg)
        model.eval()
        tokens = reader.make_tokens(tokenizer, TEXTS, cfg)
    from solvers.llm_id.grouping import group_passages
    want = reader.combine(*reader.predict(model, tokens, group_passages(TEXTS), cfg), cfg.centred_weight)
    infer.read_one(tmp_path / "r", None, tmp_path / "test.csv", tmp_path / "out.npy")
    assert np.allclose(np.load(tmp_path / "out.npy"), want, atol=1e-4)
    monkeypatch.setattr("solvers.llm_id.grouping.group_passages", lambda *a, **k: pytest.fail("passages were compared"))
    infer.read_one(tmp_path / "r", None, tmp_path / "test.csv", tmp_path / "alone.npy", alone=True)
    assert np.allclose(np.load(tmp_path / "alone.npy"), reader.predict(model, tokens, [[i] for i in range(6)], cfg)[0], atol=1e-4)


def test_gemma_is_read_out_of_its_multimodal_checkpoint(tmp_path):
    from solvers.llm_id import bicluster, reader
    text = backbone("gemma")
    vision = dict(hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=8, global_head_dim=8,
                  position_embedding_size=16)
    whole = tf.Gemma4ForConditionalGeneration(tf.Gemma4Config(text_config=text.config.to_dict(), vision_config=vision, audio_config=None))
    whole.model.language_model.load_state_dict(text.state_dict())
    whole.save_pretrained(tmp_path / "base")
    checkpoint(tmp_path / "r", backbone("gemma"))
    args = dict(tokenizer=WordTokenizer())
    model, tokens, cfg = bicluster.load(tmp_path / "r", TEXTS, "cpu", base=tmp_path / "base", **args)
    plain = bicluster.load(tmp_path / "r", TEXTS, "cpu", backbone=backbone("gemma"), **args)[0]
    assert type(model.backbone).__name__ == "Gemma4TextModel"
    a, b = (reader.predict(m, tokens, GROUPS, cfg)[0] for m in (model, plain))
    assert np.allclose(a, b, atol=1e-5)


def test_soup_averages_our_adapters_and_refuses_strangers(tmp_path):
    from safetensors.torch import load_file, save_file
    from solvers.llm_id.bicluster import main

    config = {"base": "b", "rank": 4, "alpha": 8, "layout": "cluster", "lr": 1.0}
    for i, value in enumerate((1.0, 2.0, 6.0)):
        (tmp_path / f"f{i}").mkdir()
        save_file({"plain.weight": torch.full((2, 3), value), "x.A": torch.eye(2) * value}, str(tmp_path / f"f{i}" / "adapter.safetensors"))
        (tmp_path / f"f{i}" / "meta.json").write_text(json.dumps({"config": config, "labels": LABELS, "depths": [2, 3]}))
    folders = [str(tmp_path / f"f{i}") for i in range(3)]
    main(["soup", "--reader", *folders, "--out", str(tmp_path / "out")])
    got = load_file(str(tmp_path / "out" / "adapter.safetensors"))
    assert torch.allclose(got["plain.weight"], torch.full((2, 3), 3.0)) and torch.allclose(got["x.A"], torch.eye(2) * 3)
    assert got["x.A"].dtype == torch.float32 and json.loads((tmp_path / "out" / "meta.json").read_text())["soup"] == folders
    (tmp_path / "f2" / "meta.json").write_text(json.dumps({"config": {**config, "rank": 8}, "labels": LABELS, "depths": [2, 3]}))
    with pytest.raises(ValueError, match="rank"):
        main(["soup", "--reader", *folders, "--out", str(tmp_path / "out")])
