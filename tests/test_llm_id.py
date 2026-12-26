"""solvers/llm_id on synthetic text: no competition data, no downloads, no GPU."""
import json

import numpy as np
import pandas as pd
import pytest

from solvers.llm_id import cv, features, grouping, infer, pool, stack
from solvers.llm_id.labels import INDEX, K, LABELS, PROVIDER_OF, encode

TOPICS = "tides glacier enzyme violin harbor theorem orchard satellite falcon monastery granite pendulum".split()


def fake_data(n_prompts=20, seed=0):
    """Every 'model' has its own habits (a pet word, a dash rate, a sentence length); every prompt has its own topic words."""
    rng, rows = np.random.RandomState(seed), []
    filler = "the a of and to in it that is was for on with as by this from or".split()
    for p in range(n_prompts):
        topic = [f"{TOPICS[p % 12]}{p}{s}" for s in ("ing", "ous", "ity", "ward")]
        for m in range(K):
            words = []
            for s in range(6):
                sent = list(rng.choice(filler, 5 + m % 5)) + list(rng.choice(topic, 2)) + [f"habit{m}"] * (rng.rand() < 0.7)
                rng.shuffle(sent)
                words.append(" ".join(sent).capitalize() + (" — indeed." if rng.rand() < m / K else "."))
            rows.append((f"id{p}_{m}", f"p{p:03d}", " ".join(words), LABELS[m]))
    return pd.DataFrame(rows, columns=["id", "prompt_id", "text", "model"])


@pytest.fixture(scope="module")
def data():
    return fake_data()


def test_labels():
    assert K == 18 == len(set(LABELS)) and PROVIDER_OF.max() == 5
    assert encode(["gpt-5.5"])[0] == INDEX["gpt-5.5"]
    with pytest.raises(Exception):
        encode(["gpt-2"])


def test_folds_keep_prompts_together_and_ignore_row_order(data):
    f = cv.prompt_folds(data.prompt_id)
    assert data.assign(f=f).groupby("prompt_id").f.nunique().max() == 1
    assert sorted(np.unique(f)) == [0, 1, 2, 3, 4]
    order = np.random.RandomState(1).permutation(len(data))
    assert (cv.prompt_folds(data.prompt_id.to_numpy()[order]) == f[order]).all()


def test_balanced_accuracy_weighs_classes_equally():
    assert cv.balanced_accuracy([0] * 9 + [1], [0] * 10) == 0.5
    r = cv.report(np.arange(K), np.arange(K))
    assert r["balanced_accuracy"] == 1 and r["provider_accuracy"] == 1


def test_sparse_subsets(data):
    for idx in cv.sparse_subsets(data.prompt_id, per_prompt=2, n=3):
        assert (data.prompt_id.iloc[idx].value_counts() == 2).all()


def test_stylometry_survives_odd_text():
    X, names = features.stylometry(["", "word", "No punctuation here", 'A "quote" — yes; no? 3.5% (x)!'])
    assert X.shape == (4, len(names)) and np.isfinite(X).all()


def test_blend_finds_the_good_member_and_mix_rule():
    rng = np.random.RandomState(0)
    y = np.repeat(np.arange(K), 30)
    good, noise = np.eye(K)[y] * 2 + rng.randn(len(y), K), rng.randn(len(y), K)
    b = stack.Blend().fit({"noise": noise, "good": good * 50}, y)
    w = dict(zip(b.names, b.weights))
    assert w["good"] > 5 * w["noise"]
    p = b.predict({"good": good * 50, "noise": noise})
    assert np.allclose(np.exp(p).sum(1), 1)
    # Pushing totals to uniform must hurt when the mix is uneven: this is why the label is a plain argmax.
    # (Needs many rows: with 30 per model the rare models have 2 rows each and the comparison is noise.)
    y = np.repeat(np.arange(K), 200)
    p = stack.log_softmax(2 * (np.eye(K)[y] * 2 + rng.randn(len(y), K)))
    r = stack.mix_experiment(p, y, skew=(1.5,), strengths=(0.0, 1.0), n=20)[1.5]
    assert r[0.0] > r[1.0]


def test_members_learn_the_fake_habits(data):
    from solvers.llm_id import members
    f = cv.prompt_folds(data.prompt_id)
    y, tr = encode(data.model), f != 0
    t = data.text.to_numpy(object)
    out = members.fit_predict(t[tr], y[tr], t[~tr], threads=1, gbm_rounds=5)
    assert all(v.shape == ((~tr).sum(), K) and np.isfinite(v).all() for v in out.values())
    assert cv.balanced_accuracy(y[~tr], out["mix_svc"].argmax(1)) > 0.5


def test_grouping_finds_prompts(data):
    rows = next(iter(cv.sparse_subsets(data.prompt_id, per_prompt=3, n=1)))
    d = data.iloc[rows]
    groups = grouping.group_passages(d.text)
    assert sorted(i for g in groups for i in g) == list(range(len(d))) and max(map(len, groups)) <= 4
    q = grouping.pair_quality(groups, d.prompt_id)
    assert q["precision"] > 0.9 and q["recall"] > 0.9
    assert grouping.group_passages([]) == [] and grouping.group_passages(["x"]) == [[0]]
    assert len(grouping.group_passages(["", ""])) == 2


def test_virtual_tests_are_sparse(data):
    sets = grouping.virtual_tests(data.prompt_id, np.arange(len(data)), np.random.RandomState(0), per_prompt=3)
    assert sorted(i for s in sets for i in s) == list(range(len(data)))
    assert all(data.prompt_id.iloc[s].value_counts().max() <= 3 for s in sets)


@pytest.mark.parametrize("name,label", [
    ("anthropic/claude-opus-4.6", "claude-opus-4-6"), ("anthropic/claude-sonnet-5@default", "claude-sonnet-5"),
    ("openai/gpt-5.5-2026-04-23", "gpt-5.5"), ("qwen/qwen3.8-max-0902", "qwen3.8-max"), ("claude-opus-5-default", "claude-opus-5"),
    ("qwen/qwen3.8-max-prime", ""), ("glm-5.3-air", ""), ("", ""), (None, "")])
def test_served_name(name, label):
    assert pool.served_name(name) == label


def test_pool_rules():
    assert pool.licence_ok("CC BY-SA 4.0") and pool.licence_ok("CC0-1.0") and pool.licence_ok("Attribution 4.0 International (CC BY 4.0)")
    assert not pool.licence_ok("CC BY-NC 4.0") and not pool.licence_ok("unknown")
    train = fake_data(12, seed=5)
    fresh, body = fake_data(16, seed=9), "Plain words about something entirely different and quite long, " * 6
    row = {"model": "gpt-5.5", "source_license": "CC0", "gen_served_model": "openai/gpt-5.5", "flag_kb_proxy_after_ruling": False,
           "flag_gemini37_routing_risk": False, "flag_near_train_prompt": False, "flag_train_prompt_regen": False}
    ok = body + "end."
    bad = [{"text": train.text[0]}, {"text": fresh.text[1]}, {"text": "# Title\n" + ok}, {"text": "Short."},
           {"text": ok + " Two.", "gen_served_model": "openai/gpt-5.6-sol"}, {"text": ok + " Three.", "source_license": "CC BY-NC 4.0"},
           {"text": ok + " Four.", "flag_near_train_prompt": True}, {"text": ok}]
    df = pd.DataFrame([{**row, "text": ok}] + [{**row, **b} for b in bad])
    kept = pool.select(df, train, log=lambda *_: None)
    assert kept.index.tolist() == [0]


def test_submission_is_always_valid(tmp_path):
    out = tmp_path / "submission.parquet"
    infer.write_submission(["a", "b"], ["gpt-5.5", "kimi-k3"], out)
    assert pd.read_parquet(out).to_dict("list") == {"id": ["a", "b"], "model": ["gpt-5.5", "kimi-k3"]}
    with pytest.raises(AssertionError):
        infer.write_submission(["a", "a"], ["gpt-5.5", "kimi-k3"], out)
    assert len(pd.read_parquet(out)) == 2


# ---- reader: plain logic first, then a tiny random model (needs torch and transformers)

def test_groups_and_packs():
    from solvers.llm_id import reader
    prompts = np.repeat(["a", "b", "c"], [5, 1, 9])
    groups = reader.make_groups(prompts, np.random.RandomState(0))
    assert sorted(i for g in groups for i in g) == list(range(15))
    assert all(len(set(prompts[g])) == 1 and len(g) <= 4 for g in groups)
    packs = reader.make_packs(groups, [10] * 15, 40)
    assert [g for p in packs for g in p] == groups and all(sum(map(len, p)) <= 4 for p in packs)


def test_combine_uses_the_centred_head_only_in_groups():
    from solvers.llm_id import reader
    rng = np.random.RandomState(0)
    a, b = (stack.log_softmax(rng.randn(2, K)) for _ in range(2))
    z = reader.combine(a, b, np.array([True, False]), 0.3)
    assert np.allclose(np.exp(z).sum(1), 1) and np.allclose(z[1], a[1]) and not np.allclose(z[0], a[0])


class WordTokenizer:
    """Hash words to ids; enough for the reader's needs."""
    eos_token_id, pad_token_id = 1, 0

    def __call__(self, text, add_special_tokens=False):
        import zlib
        return {"input_ids": [2 + zlib.crc32(w.encode()) % 500 for w in text.split()]}


@pytest.fixture
def tiny():
    pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    import torch
    from solvers.llm_id import reader

    def make(mode="joint", **kw):
        torch.manual_seed(0)
        conf = tf.Qwen3Config(vocab_size=512, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=8, attn_implementation="sdpa")
        cfg = reader.Config(mode=mode, quant="none", rank=4, alpha=8, depths=2, dropout=0.0, pack_tokens=400, accumulate=1, **kw)
        return reader.build_reader(reader.trim(tf.Qwen3Model(conf), 3), cfg), cfg
    return make


def test_joint_reading_sees_its_group_and_nothing_else(tiny, data):
    from solvers.llm_id import reader
    model, cfg = tiny()
    tokens = reader.Tokens(WordTokenizer(), data.text[:6], cfg)
    reader.check_joint(model, tokens)
    names = reader.trainable(model)
    assert names and not any("base" in n for n in names)          # only LoRA, norms and heads train


def test_single_mode_does_not_depend_on_the_batch(tiny, data):
    from solvers.llm_id import reader
    model, cfg = tiny("single")
    tokens = reader.Tokens(WordTokenizer(), data.text[:4], cfg)
    model.eval()
    for h in (model.plain, model.centred):
        h.weight.data.normal_()
    one = reader.predict(model, tokens, [[0]], cfg)[0][0]
    many = reader.predict(model, tokens, [[0], [1], [2], [3]], cfg)[0][0]
    assert np.allclose(one, many, atol=1e-4)


def test_training_learns_resumes_and_reloads(tiny, data, tmp_path):
    from solvers.llm_id import reader
    y, prompts = encode(data.model), data.prompt_id.to_numpy(str)
    model, cfg = tiny(lr=3e-3, head_lr=3e-2, stage2_epochs=6.0)
    tokens = reader.Tokens(WordTokenizer(), data.text, cfg)
    args = (tokens, prompts, y, cfg, 2, tmp_path / "a")
    assert reader.train_stage(model, *args, deadline=0, log=lambda *_: None) is False        # stops at once, keeps its state
    assert (tmp_path / "a" / "resume.pt").exists()
    log = []
    assert reader.train_stage(model, *args, log=log.append)
    assert any("resuming" in s for s in log) and not (tmp_path / "a" / "resume.pt").exists()
    groups = [[i] for i in range(len(y))]
    before = reader.combine(*reader.predict(model, tokens, groups, cfg), 0.25)
    assert cv.balanced_accuracy(y, before.argmax(1)) > 3 / K
    again, _ = tiny(lr=3e-3, stage2_epochs=6.0)
    reader.load_adapter(again, tmp_path / "a")
    after = reader.combine(*reader.predict(again, tokens, groups, cfg), 0.25)
    assert np.allclose(before, after, atol=1e-3)
    assert json.loads((tmp_path / "a" / "meta.json").read_text())["labels"] == LABELS


@pytest.mark.parametrize("family", ["Phi3", "Mistral", "Llama"])
def test_other_backbones_read_jointly(family, data):
    """Phi-4 and Mistral-24B: every linear layer gets LoRA and the group mask is respected."""
    pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from solvers.llm_id import reader
    kw = {"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 1} if family == "Phi3" else {}
    conf = getattr(tf, f"{family}Config")(vocab_size=512, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                                          num_key_value_heads=2, attn_implementation="sdpa", **kw)
    cfg = reader.Config(quant="none", rank=4, alpha=8, depths=2, pack_tokens=400)
    model = reader.build_reader(reader.trim(getattr(tf, f"{family}Model")(conf), 2), cfg)
    reader.check_joint(model, reader.Tokens(WordTokenizer(), data.text[:6], cfg))


def test_divergence_stops_the_run(tiny, data, tmp_path):
    from solvers.llm_id import reader
    model, cfg = tiny(lr=1e-3, head_lr=30.0, stage2_epochs=40.0)
    cfg.pack_tokens = 150
    tokens = reader.Tokens(WordTokenizer(), data.text, cfg)
    with pytest.raises(RuntimeError, match="diverging|not finite"):
        reader.train_stage(model, tokens, data.prompt_id.to_numpy(str), encode(data.model), cfg, 2, tmp_path / "d", log=lambda *_: None)


def test_queue_picks_rates_and_builds_commands(tmp_path):
    from solvers.llm_id import run_queue as q
    assert q.best_rates({"lr_1e-4_1e-4": 0.29, "lr_2e-4_1e-4": 0.33, "lr_1e-4_3e-4": None}) == ("2e-4", "1e-4")
    assert q.best_rates({}) == ("1e-4", "1e-4")
    f = tmp_path / "m.jsonl"
    f.write_text('{"repo": "a", "path": "old"}\n{"repo": "a", "path": "new"}\n')
    assert q.base_path("a", f) == "new"
    from solvers.llm_id.reader import PRESETS
    assert all(p in PRESETS and PRESETS[p].base == repo for _, p, repo in q.READERS)


def test_queue_runs_resumes_and_survives_a_crash(tmp_path, monkeypatch):
    import sys
    import types
    from pathlib import Path
    from solvers.llm_id import run_queue as q
    monkeypatch.setitem(sys.modules, "fcntl", types.SimpleNamespace(flock=lambda *_: None, LOCK_EX=1, LOCK_NB=2))
    monkeypatch.setattr(q, "HOME", tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "llm/out").mkdir(parents=True)
    (tmp_path / "runs").mkdir()
    (tmp_path / "llm/models.jsonl").write_text("\n".join(json.dumps({"repo": r[2], "path": "/w/" + r[0]}) for r in q.READERS))
    calls, crash = [], {"phi4"}

    def fake(name, args, **kw):
        calls.append(name)
        out = Path(args[args.index("--out") + 1])
        out.mkdir(exist_ok=True)
        if name in crash:
            return 1
        if name.startswith("lr_"):
            (out / "result.json").write_text(json.dumps({"stage1": 0.4 if name == "lr_2e-4_1e-4" else 0.3}))
        elif name == "base" or name.startswith("blend"):
            (out / "oof.npz").write_bytes(b"x")
            (out / "report.json").write_text(json.dumps({"blend": 0.5}))
        elif name.startswith("verify"):
            (out / "result.json").write_text(json.dumps({"oof": 0.6, "verify": {"saved": 0.6}}))
        else:
            assert "lr=2e-4" in args
            (out / "final").mkdir()
            (out / "final/meta.json").write_text("{}")
            (out / f"{name}_joint.npz").write_bytes(b"x")
            (out / "result.json").write_text(json.dumps({"oof": 0.6}))
        return 0

    monkeypatch.setattr(q, "guarded", fake)
    q.main()
    assert calls.count("qwen8b") == 1 and "verify_mistral24b" in calls and "verify_phi4" not in calls and "blend_3" in calls
    assert json.loads((tmp_path / "runs/llm-result-phi4.txt").read_text())["exit"] == 1
    calls.clear()
    crash.clear()
    q.main()                                                        # only the crashed reader runs again; blends are cheap
    assert "phi4" in calls and "base" not in calls and not {"qwen8b", "qwen14b", "mistral24b"} & set(calls) and "blend_4" in calls


def test_estimates_fit_their_machines():
    from solvers.llm_id import reader
    for r in reader.estimate():
        assert r["memory_gib"] < r["fits_gib"], r


def _notebook_inputs(tmp_path, data):
    """What Kaggle would mount: our packed files, the competition's files and one base model, each somewhere under input/."""
    from solvers.llm_id import pack

    adapter = tmp_path / "trained" / "final"
    adapter.mkdir(parents=True)
    (adapter / "adapter.safetensors").write_bytes(b"weights")
    (adapter / "meta.json").write_text(json.dumps({"config": {"name": "r8", "base": "Org/Big-8B-Base"}}))
    np.savez(tmp_path / "r8.npz", ids=data.id.to_numpy(str), logp=np.zeros((len(data), K)))
    np.savez(tmp_path / "oof.npz", ids=data.id.to_numpy(str))
    pd.DataFrame({"text": [f"t{i}" for i in range(72)], "model": LABELS * 4, "prompt_group": "g"}).to_parquet(tmp_path / "pool.parquet")
    inputs = tmp_path / "input"
    pack.pack(inputs / "datasets" / "me" / "assets", tmp_path / "oof.npz", tmp_path / "pool.parquet", 2,
              [("r8", adapter, "8b-base", tmp_path / "r8.npz")])
    comp = inputs / "competitions" / "name-that-llm"
    comp.mkdir(parents=True)
    data.to_csv(comp / "train.csv", index=False)
    data[["id", "text"]].head(5).to_csv(comp / "test.csv", index=False)
    model = inputs / "models" / "org" / "big" / "8b-base" / "1"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    return inputs


def test_pack_holds_only_what_the_notebook_needs(tmp_path, data):
    assets = _notebook_inputs(tmp_path, data) / "datasets" / "me" / "assets"
    small = pd.read_parquet(assets / "pool.parquet")
    assert list(small.columns) == ["text", "model"] and (small.model.value_counts() == 2).all()
    assert (assets / "code" / "solvers" / "llm_id" / "infer.py").exists()
    assert not list(assets.rglob("__pycache__")) and not list(assets.rglob("train.csv"))


def test_notebook_finds_its_inputs_wherever_they_are_mounted(tmp_path, data):
    from solvers.llm_id import kaggle_notebook as nb

    inputs = _notebook_inputs(tmp_path, data)
    for folder in ("8b", "4b-base"):                          # other variations of the same model must not be picked up
        (inputs / "models" / "org" / "big" / folder / "1").mkdir(parents=True)
        (inputs / "models" / "org" / "big" / folder / "1" / "config.json").write_text("{}")
    code, args = nb.command(inputs, tmp_path / "submission.parquet", hours=8)
    assert (code / "solvers" / "llm_id" / "infer.py").exists()
    adapter, base, oof = args[args.index("--reader") + 1].split("=", 1)[1].split(";")
    assert base.replace("\\", "/").endswith("org/big/8b-base/1") and adapter.endswith("r8") and oof.endswith("r8.npz")
    assert args[args.index("--test") + 1].endswith("test.csv")


def test_notebook_leaves_out_a_reader_without_base_weights(tmp_path, data):
    import shutil

    from solvers.llm_id import kaggle_notebook as nb

    inputs = _notebook_inputs(tmp_path, data)
    shutil.rmtree(inputs / "models")
    assert "--reader" not in nb.command(inputs, tmp_path / "submission.parquet", hours=8)[1]


def test_pool_size_travels_with_the_scores_it_produced(tmp_path):
    np.savez(tmp_path / "old.npz", ids=["a"])
    np.savez(tmp_path / "new.npz", ids=["a"], pool_per_model=4000)
    old, new = np.load(tmp_path / "old.npz"), np.load(tmp_path / "new.npz")
    assert pool.pool_size(new) == 4000 == pool.pool_size(new, 4000) and pool.pool_size(old, 1000) == 1000
    for z, given in ((new, 1000), (old, 0)):
        with pytest.raises(SystemExit):
            pool.pool_size(z, given)
