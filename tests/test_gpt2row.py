"""gpt2row, GPT-2 as a row classifier. A tiny random GPT-2 on the CPU stands in for the real one; nothing here touches
the network. Fitting tests skip without torch, tokenizers or safetensors."""
import json
import urllib.request

import joblib
import numpy as np
import pandas as pd
import pytest

import models.gpt2_files as files
import models.neural as neural
from agents.base import build_context
from agents.heuristic import HeuristicAgent
from competitions.mock import create_mock_competition
from competitions.original import register_original
from experiments import service
from experiments.scheduler import Scheduler
from experiments.spec import SpecError, normalize_spec, resolve_resource
from models.tabular import get_family

TINY = dict(epochs=6, batch_size=32, lr=5e-3, warmup_steps=20, dropout=0.0, pretrain_epochs=2)
D, LAYERS, HEADS = 32, 2, 2


def byte_symbols():
    """GPT-2's printable stand-in for each byte: printable bytes stand for themselves, the rest follow from 256."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    spare = iter(range(256, 512))
    return [chr(b) if b in keep else chr(next(spare)) for b in range(256)]


def write_tiny_gpt2(folder):
    """Random GPT-2 files in the layout of the real ones."""
    from safetensors.numpy import save_file
    symbols, space = byte_symbols(), byte_symbols()[32]
    digits = "0123456789"
    merges = [(space, d) for d in digits] + [(a, b) for a in digits for b in digits]
    merges += [(space, "N"), (space + "N", "o"), (space, "Y"), (space + "Y", "e"), (space + "Ye", "s"),
               ("l", "a"), ("la", "b"), ("i", "s"), (space, "is")]
    vocab = {t: i for i, t in enumerate([*symbols, *("".join(m) for m in merges), "<|endoftext|>"])}
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True}
    (folder / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "normalizer": None, "pre_tokenizer": byte_level,
        "added_tokens": [{"id": len(vocab) - 1, "special": True, "content": "<|endoftext|>", "single_word": False,
                          "lstrip": False, "rstrip": False, "normalized": True}],
        "post_processor": {**byte_level, "trim_offsets": False}, "decoder": byte_level,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "fuse_unk": False, "vocab": vocab,
                  "merges": [" ".join(m) for m in merges]}}), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps({"n_layer": LAYERS, "n_head": HEADS, "n_embd": D}))
    rng = np.random.default_rng(0)

    def w(*shape, std=0.1):
        return (rng.normal(size=shape) * std).astype("float32")
    state = {"wte.weight": w(len(vocab), D), "wpe.weight": w(256, D, std=0.02), "ln_f.weight": 1 + w(D),
             "ln_f.bias": w(D)}
    for i in range(LAYERS):
        for name, a, b in (("attn.c_attn", D, 3 * D), ("attn.c_proj", D, D), ("mlp.c_fc", D, 4 * D),
                           ("mlp.c_proj", 4 * D, D)):
            state |= {f"h.{i}.{name}.weight": w(a, b), f"h.{i}.{name}.bias": w(b)}
        for name in ("ln_1", "ln_2"):
            state |= {f"h.{i}.{name}.weight": 1 + w(D), f"h.{i}.{name}.bias": w(D)}
        state[f"h.{i}.attn.bias"] = np.tril(np.ones((1, 1, 256, 256), dtype="float32"))
    save_file(state, str(folder / "model.safetensors"))
    return state


@pytest.fixture
def gpt2(tmp_path, monkeypatch):
    """A private cache with the tiny GPT-2 in it, and no network."""
    for name in ("torch", "tokenizers", "safetensors"):
        pytest.importorskip(name)
    monkeypatch.setenv("KAGGLE_AGENT_MODEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("KAGGLE_AGENT_THREADS", "2")            # matrices this small only lose from more

    def no_network(*args, **kwargs):
        raise OSError("tests have no network")
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    folder = tmp_path / "cache" / "gpt2"
    folder.mkdir(parents=True)
    write_tiny_gpt2(folder)
    return folder


def row_text(folder, X, cats=()):
    from models.gpt2row import RowText
    return RowText((folder / "tokenizer.json").read_text(encoding="utf-8")).fit(X, list(cats))


def spell(text, piece):
    """A piece as readable text: the column's name in brackets, then its tokens separated by bars."""
    symbols = {s: chr(b) for b, s in enumerate(byte_symbols())}
    out = []
    for t in piece[piece >= 0]:
        if t >= len(text.vocab):
            out.append(f"[{text.names[t - len(text.vocab)]}]")
        else:
            out.append("".join(symbols[c] for c in text._gpt2().id_to_token(int(text.vocab[t]))))
    return "|".join(out)


def make_rows(n, seed=0):
    """b and score follow the class, a is noise."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = pd.DataFrame({"a": rng.integers(0, 2, n), "b": pd.Categorical(np.where(rng.random(n) < 0.15, 1 - y, y))
                      .rename_categories({0: "no", 1: "yes"}), "score": (rng.integers(0, 20, n) + 8 * y) / 10})
    X.loc[::17, "score"] = np.nan
    return X, y


def fit_tiny(X, y, seed=0, X_va=None, y_va=None, n_original=0, device="cpu", **over):
    fam = get_family("gpt2row")
    X = X.copy()
    X.attrs["n_original"] = n_original
    return fam.fit(X, y, X if X_va is None else X_va, y if y_va is None else y_va,
                   {**fam.defaults("binary"), **TINY, **over}, "binary", 2, ["b"], device, seed)


# Text

def test_values_keep_their_text(gpt2):
    X = pd.DataFrame({"age": [34, 35, 34, 101], "score": np.array([3.6, 10.0, -0.5, np.nan], dtype="float32"),
                      "size": np.array([0.12345678, 1234.5678, 3.0e-5, 7.7], dtype="float32"),
                      "job": pd.Categorical(["is", None, "is", "é"]), "same": 1})
    text = row_text(gpt2, X, ["job"])
    assert list(text.columns) == ["age", "score", "size", "job"]
    codes, pieces, owner = text.encode(X)
    rows = [[spell(text, pieces[c]) for c in row] for row in codes]
    assert [r[0] for r in rows] == ["[age]| 3|4", "[age]| 3|5", "[age]| 3|4", "[age]| 1|01"]
    assert [r[1].replace("|", "") for r in rows] == ["[score] 3.6", "[score] 10.0", "[score] -0.5", "[score] missing"]
    assert [r[2].replace("|", "") for r in rows] == ["[size] 0.1235", "[size] 1235", "[size] 0.00003", "[size] 7.7"]
    assert rows[0][3] == "[job]| is" and rows[1][3].replace("|", "") == "[job] missing"
    assert codes[0, 0] == codes[2, 0] and (owner[codes] == np.arange(4)).all()
    assert [spell(text, np.array(p)) for p in text.label_pieces] == ["[label]| No", "[label]| Yes"]


def test_vocabulary_comes_from_the_training_rows_and_still_writes_anything(gpt2):
    X = pd.DataFrame({"job": pd.Categorical(["lab", "x"] * 20, categories=["lab", "x", " is is"]), "n": [1, 2] * 20})
    text = row_text(gpt2, X, ["job"])
    full = text._gpt2().get_vocab()
    is_token = full[byte_symbols()[32] + "is"]
    assert is_token not in text.vocab and full["lab"] in text.vocab          # an unused category level is not looked at
    before = text.vocab.copy(), text.seen.copy()
    new = pd.DataFrame({"job": [" is", "日本", None, "x" * 500], "n": [123456, -7.25, np.inf, 2]})
    codes, pieces, _ = text.encode(new)
    assert (codes >= 0).all() and pieces.max() < text.size and pieces.shape[1] < 60
    assert spell(text, pieces[codes[0, 0]]).replace("|", "") == "[job]  is"
    assert spell(text, pieces[codes[0, 1]]).replace("|", "") == "[n] 123456"
    assert np.array_equal(before[0], text.vocab) and np.array_equal(before[1], text.seen)
    with pytest.raises(ValueError, match="No usable"):
        row_text(gpt2, pd.DataFrame({"x": np.ones(5), "empty": np.nan}))


def test_rows_are_written_in_the_order_asked_for(gpt2):
    import torch
    from models.gpt2row_net import Rows
    X, y = make_rows(40)
    text = row_text(gpt2, X, ["b"])
    codes, pieces, _ = text.encode(X)
    rows = Rows(codes, pieces, text, torch.device("cpu"), y)
    orders = torch.tensor([[3, 2, 0, 1], [1, 3, 0, 2], [0, 1, 2, 3]])                      # 3 is the label
    ids, column = rows.write(torch.tensor([5, 0, 17]), orders, 24)
    for i, r in enumerate([5, 0, 17]):
        want, owner = [], []
        for c in orders[i].tolist():
            piece = text.label_pieces[y[r]] if c == 3 else [t for t in pieces[codes[r, c]] if t >= 0]
            want += piece
            owner += [c] * len(piece)
        assert rows.lengths[r] == len(want)
        assert ids[i].tolist() == want + [text.end] * (24 - len(want))
        assert column[i].tolist() == owner + [4] * (24 - len(want))


def test_batches_cover_the_rows_once_and_group_lengths():
    pytest.importorskip("torch")
    from models.gpt2row_net import epoch_batches, lr_factor
    lengths = np.random.default_rng(0).integers(10, 50, 1003)
    plan = epoch_batches(lengths, 10, np.random.default_rng(1))
    assert plan.shape == (100, 10) and len(np.unique(plan)) == 1000
    assert np.ptp(lengths[plan], axis=1).mean() < 5
    assert not np.array_equal(plan, epoch_batches(lengths, 10, np.random.default_rng(2)))
    f = [lr_factor(s, 1000, 100) for s in range(1000)]
    assert f[0] == 0.01 and max(f) == f[99] == 1 and 0 < f[-1] < 0.01


# Network, against a slow separate implementation

def slow_gpt2(raw, wte, ids):
    """GPT-2 one position and one head at a time in float64, straight from the published weight layout.
    Returns log P(next token) after every position."""
    raw = {k: v.astype("float64") for k, v in raw.items()}

    def norm(x, name):
        return (x - x.mean()) / np.sqrt(((x - x.mean()) ** 2).mean() + 1e-5) * raw[f"{name}.weight"] + raw[f"{name}.bias"]

    def linear(x, name):
        return x @ raw[f"{name}.weight"] + raw[f"{name}.bias"]
    x = [wte[t].astype("float64") + raw["wpe.weight"][i] for i, t in enumerate(ids)]
    for b in range(LAYERS):
        qkv = [np.split(linear(norm(v, f"h.{b}.ln_1"), f"h.{b}.attn.c_attn"), 3) for v in x]
        new = []
        for i in range(len(x)):
            heads = []
            for h in range(HEADS):
                part = slice(h * D // HEADS, (h + 1) * D // HEADS)
                s = np.array([qkv[i][0][part] @ qkv[j][1][part] / np.sqrt(D / HEADS) for j in range(i + 1)])
                s = np.exp(s - s.max())
                heads.append(sum(s[j] / s.sum() * qkv[j][2][part] for j in range(i + 1)))
            new.append(x[i] + linear(np.concatenate(heads), f"h.{b}.attn.c_proj"))
        x = []
        for v in new:
            u = linear(norm(v, f"h.{b}.ln_2"), f"h.{b}.mlp.c_fc")
            u = 0.5 * u * (1 + np.tanh(np.sqrt(2 / np.pi) * (u + 0.044715 * u ** 3)))
            x.append(v + linear(u, f"h.{b}.mlp.c_proj"))
    z = np.array([wte.astype("float64") @ norm(v, "ln_f") for v in x])
    z -= z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def test_scores_match_a_slow_reference(gpt2):
    """Weights, embeddings of the new tokens, reading order, label mapping and per-column sums in one go."""
    import torch
    from safetensors.numpy import load_file
    from models.gpt2row_net import GPT2, Rows, score
    X, y = make_rows(60)
    text = row_text(gpt2, X, ["b"])
    raw = load_file(str(gpt2 / "model.safetensors"))
    names = [raw["wte.weight"][ids].mean(0) for ids in text.gpt2_ids([", a is", ", b is", ", score is", ", label is"])]
    wte = np.concatenate([raw["wte.weight"][text.vocab], np.stack(names)])
    new = pd.DataFrame({"a": [1, 0, 7], "b": ["yes", "no", "never"], "score": [2.9, np.nan, 55.5]})
    codes, pieces, _ = text.encode(new)
    order = np.array([2, 0, 1])
    net = GPT2.from_pretrained(gpt2, text, 0.1)
    got = score(net, Rows(codes, pieces, text, torch.device("cpu")), order, 64).numpy()
    for r in range(3):
        want = np.zeros(3)
        for label, sign in ((1, 1), (0, -1)):
            ids, owner = list(text.label_pieces[label]), [None] * len(text.label_pieces[label])
            for c in order:
                piece = [int(t) for t in pieces[codes[r, c]] if t >= 0]
                ids, owner = ids + piece, owner + [c] * len(piece)
            ids, owner = ids + [text.end], owner + [None]
            lp = slow_gpt2(raw, wte, ids[:-1])
            for i in range(len(text.label_pieces[label]), len(ids)):
                c = order[-1] if i == len(ids) - 1 else owner[i]
                if i == len(ids) - 1 or text.seen[c, ids[i]]:
                    want[c] += sign * lp[i - 1, ids[i]]
        assert np.allclose(got[r], want, atol=2e-4), r
    assert np.abs(got[:2]).min() > 1e-3
    other = score(net, Rows(codes, pieces, text, torch.device("cpu")), np.array([0, 1, 2]), 64).numpy()
    assert np.abs(other - got).max() > 1e-2                                    # another order is another score


def test_padding_and_later_tokens_never_change_earlier_ones(gpt2):
    import torch
    from models.gpt2row_net import GPT2
    X, _ = make_rows(60)
    net = GPT2.from_pretrained(gpt2, row_text(gpt2, X, ["b"]), 0.0)
    ids = torch.randint(0, 50, (2, 12), generator=torch.Generator().manual_seed(0))
    other = ids.clone()
    other[:, 7:] = 3
    a, b = net(ids).detach(), net(other).detach()
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-5) and not torch.allclose(a[:, 7:], b[:, 7:], atol=1e-2)


# Fitting

def test_learns_the_classes_and_the_prior(gpt2, tmp_path):
    from sklearn.metrics import roc_auc_score
    X, y = make_rows(900)
    keep = (y == 1) | (np.random.default_rng(3).random(900) < 0.5)             # two positives for each negative
    X, y = X[keep].reset_index(drop=True), y[keep]
    fit = fit_tiny(X, y, epochs=12)
    new, y_new = make_rows(600, seed=1)
    fam = get_family("gpt2row")
    p = fam.predict(fit.model, new, "binary")
    auc = roc_auc_score(y_new, p)
    assert auc > 0.85                                                          # about 0.93 is the best possible
    assert p.mean() > 0.55 and fit.model.prior == pytest.approx(np.log(y.sum() / (len(y) - y.sum())))
    assert fit.best_iteration == 12 and sum(fit.importance.values()) == pytest.approx(1)
    assert list(fit.importance)[-1] == "a"
    # Columns are found by name, wherever they stand in the frame.
    assert np.allclose(fam.predict(fit.model, new[["score", "b", "a"]], "binary"), p, atol=1e-5)
    # The checks above would notice swapped labels, a column read as another one, or the wrong reading order.
    swapped = joblib.load(_dump(fit.model, tmp_path))
    swapped.text.label_pieces = swapped.text.label_pieces[::-1]
    assert roc_auc_score(y_new, swapped.predict(new)) == pytest.approx(1 - auc, abs=0.01)
    shuffled = new.assign(b=new["b"].sample(frac=1, random_state=0).values,
                          score=new["score"].sample(frac=1, random_state=1).values)
    assert roc_auc_score(y_new, fit.model.predict(shuffled)) < 0.6
    misread = joblib.load(_dump(fit.model, tmp_path))
    misread.order = misread.order[::-1]
    assert not np.allclose(misread.predict(new), p, atol=0.02)
    odd = new.head(3).assign(b=["never seen", None, "yes"], a=np.nan, score=np.inf)
    assert np.isfinite(fam.predict(fit.model, odd, "binary")).all()
    assert len(fam.predict(fit.model, new.head(0), "binary")) == 0
    # Saved models are small and predict the same.
    assert {v.dtype for v in fit.model.state.values()} == {np.dtype("float16")}
    assert np.allclose(joblib.load(_dump(fit.model, tmp_path)).predict(new), p, atol=1e-6)


def _dump(model, folder):
    joblib.dump(model, folder / "m.joblib", compress=3)
    return folder / "m.joblib"


def test_same_seed_reproduces_and_the_seed_sets_the_order(gpt2):
    import torch
    X, y = make_rows(300)
    state, precision = torch.get_rng_state(), torch.get_float32_matmul_precision()
    a = fit_tiny(X, y, seed=1, epochs=1, dropout=0.1).model
    assert torch.equal(torch.get_rng_state(), state) and torch.get_float32_matmul_precision() == precision
    b, c = (fit_tiny(X, y, seed=s, epochs=1, dropout=0.1).model for s in (1, 2))
    assert np.array_equal(a.order, b.order) and np.allclose(a.predict(X), b.predict(X))
    assert not np.allclose(a.predict(X), c.predict(X))
    assert len({tuple(np.random.default_rng(s).permutation(3)) for s in range(8)}) > 2


def test_training_ignores_the_validation_fold(gpt2):
    X, y = make_rows(300)
    strange = pd.DataFrame({"a": [77, 88], "b": pd.Categorical(["lab", "is"]), "score": [1e6, -3.25]})
    one = fit_tiny(X, y, epochs=1, X_va=X.head(50), y_va=y[:50]).model
    two = fit_tiny(X, y, epochs=1, X_va=strange, y_va=np.array([1, 1])).model
    assert np.array_equal(one.text.vocab, two.text.vocab) and np.array_equal(one.text.seen, two.text.seen)
    assert all(np.array_equal(one.state[k], two.state[k]) for k in one.state) and one.prior == two.prior


def test_original_rows_come_first_and_only_once(gpt2, monkeypatch):
    import models.gpt2row_net as nets
    seen, train = [], nets.train

    def spy(net, rows, order, cfg, **kw):
        seen.append((rows.n, None if order is None else len(order), kw["epochs"], kw["seed"]))
        return train(net, rows, order, cfg, **kw)
    monkeypatch.setattr(nets, "train", spy)
    X, y = make_rows(300)
    orig, y_orig = make_rows(80, seed=5)
    both, y_both = pd.concat([X.astype({"b": str}), orig.astype({"b": str})], ignore_index=True), np.r_[y, y_orig]
    m = fit_tiny(both, y_both, n_original=80, epochs=1).model
    assert seen == [(80, None, 2, 1000), (300, 3, 1, 0)]
    assert m.prior == pytest.approx(np.log(y.sum() / (300 - y.sum())))         # of the competition's rows alone
    fit_tiny(both, y_both, n_original=80, epochs=1, seed=9)
    assert seen[2:] == [(300, 3, 1, 9)]                                        # the first stage came from the cache
    fit_tiny(both, y_both, n_original=80, epochs=1, pretrain_lr=1e-4)
    assert len(seen) == 5                                                      # other parameters, another first stage
    plain = fit_tiny(X, y, epochs=1).model
    assert len(seen) == 6 and not np.allclose(plain.predict(X), m.predict(X))
    fit_tiny(both, y_both, n_original=80, epochs=1, pretrain_epochs=0)
    assert len(seen) == 7


def test_new_tokens_start_from_gpt2_after_the_first_stage(gpt2):
    from models.gpt2row_net import GPT2
    old = row_text(gpt2, pd.DataFrame({"n": [1, 2], "gone": [3, 4], "label": [5, 6]}))
    new = row_text(gpt2, pd.DataFrame({"job": ["lab", "is"], "n": [1, 2]}), ["job"])
    start = GPT2.from_pretrained(gpt2, new, 0.0).state_dict()["wte.weight"].numpy()
    weights = {k: v.numpy() + 1 for k, v in GPT2.from_pretrained(gpt2, old, 0.0).state_dict().items()}
    after = GPT2.from_pretrained(gpt2, new, 0.0, (old, weights)).state_dict()["wte.weight"].numpy()
    moved = np.isclose(after - start, 1, atol=1e-5).all(1)
    kept = np.array([t in old.vocab for t in new.vocab] + [False, True, True])                 # job, n, label
    assert np.array_equal(moved, kept) and np.allclose(after[~kept], start[~kept]) and (~kept).sum() >= 2


def test_oom_halves_the_batches(gpt2, monkeypatch):
    import torch
    import models.gpt2row_net as nets
    train, score, seen = nets.train, nets.score, []

    def flaky(real, size):
        def run(*args, **kw):
            seen.append(size(args, kw))
            if len(seen) in (1, 3):
                raise torch.OutOfMemoryError("CUDA out of memory")
            return real(*args, **kw)
        return run
    monkeypatch.setattr(nets, "train", flaky(train, lambda a, k: k["batch"]))
    monkeypatch.setattr(nets, "score", flaky(score, lambda a, k: a[3]))
    X, y = make_rows(100)
    fit_tiny(X, y, epochs=1)
    assert seen == [32, 16, nets.SCORE_TOKENS, nets.SCORE_TOKENS // 2]


def test_clear_errors(gpt2, monkeypatch):
    X, y = make_rows(60)
    fam = get_family("gpt2row")
    with pytest.raises(ValueError, match="binary"):
        fam.fit(X, y, X, y, fam.defaults("binary"), "multiclass", 3, [], "cpu", 0)
    with pytest.raises(ValueError, match="dropout"):
        fit_tiny(X, y, dropout=1.0)
    with pytest.raises(ValueError, match="both classes"):
        fit_tiny(X, np.zeros(60))
    with pytest.raises(ValueError, match="at most 256"):
        fit_tiny(X.assign(**{f"t{i}": [f"{r}" * 40 for r in range(60)] for i in range(6)}), y)
    with monkeypatch.context() as m:
        m.setattr("models.gpt2row.torch_installed", lambda: False)
        with pytest.raises(RuntimeError, match="needs PyTorch"):
            fit_tiny(X, y)
    with monkeypatch.context() as m:
        m.setattr("models.gpt2row.missing_packages", lambda: ["tokenizers"])
        with pytest.raises(RuntimeError, match="pip install tokenizers"):
            fit_tiny(X, y)
    with monkeypatch.context() as m:
        m.setitem(neural.CPU_MAX_ROWS_BY_MODEL, "gpt2row", 10)
        with pytest.raises(RuntimeError, match="needs a CUDA GPU"):
            fit_tiny(X, y)


# Weight files (no torch needed)

def test_missing_weights_say_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_AGENT_MODEL_CACHE", str(tmp_path))

    def offline(*args, **kwargs):
        raise OSError("no route")
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    with pytest.raises(RuntimeError, match="could not be downloaded.*no route"):
        files.gpt2_dir()


def test_a_download_with_the_wrong_content_is_refused(tmp_path, monkeypatch):
    import hashlib
    import io
    monkeypatch.setenv("KAGGLE_AGENT_MODEL_CACHE", str(tmp_path))
    urls = []

    def fake(url, timeout):
        urls.append(url)
        return io.BytesIO(b"{}")
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    with pytest.raises(RuntimeError, match="checksum"):
        files.gpt2_dir()
    assert not list((tmp_path / "gpt2").iterdir())
    monkeypatch.setattr(files, "FILES", {"config.json": hashlib.sha256(b"{}").hexdigest()})
    assert [p.name for p in files.gpt2_dir().iterdir()] == ["config.json"]
    assert files.gpt2_dir() and len(urls) == 2 and files.REVISION in urls[0]            # the second call is cached
    assert not any(name.endswith((".bin", ".pt", ".pkl", ".ckpt")) for name in files.FILES)


# Specs, rules, routing, proposals and time limits (no torch needed)

SETTINGS = {"resources": {"use_gpu": "auto", "gpu_min_rows": 50000}}


def test_spec_declares_what_it_needs(monkeypatch):
    spec = normalize_spec({"model": "gpt2row"}, "binary")
    assert spec["requires"] == ["pretrained_models"]
    assert normalize_spec({"model": "gpt2row", "use_original": True}, "binary")["requires"] == \
        ["external_data", "pretrained_models"]
    assert normalize_spec({"model": "gentf"}, "binary")["requires"] == []
    with pytest.raises(SpecError, match="gpt2row only supports binary"):
        normalize_spec({"model": "gpt2row"}, "regression")
    monkeypatch.setattr(neural, "torch_installed", lambda: True)
    monkeypatch.setattr("experiments.spec.missing_packages", lambda: [])
    assert resolve_resource(spec, 600_000, {"torch": True}, SETTINGS) == "gpu"
    assert resolve_resource(spec, 1_000, {"torch": False}, SETTINGS) == "cpu"
    with pytest.raises(SpecError, match="limited to 1000 rows"):
        resolve_resource(spec, 1_001, {"torch": False}, SETTINGS)
    monkeypatch.setattr("experiments.spec.missing_packages", lambda: ["safetensors"])
    with pytest.raises(SpecError, match="safetensors"):
        resolve_resource(spec, 500, {"torch": True}, SETTINGS)


def _allow(ws, **rules):
    config = ws.load_config()
    config["rules"].update(rules)
    ws.save_config(config)


def test_blocked_until_the_rules_allow_it(make_comp, tracker, monkeypatch):
    monkeypatch.setattr(neural, "torch_installed", lambda: True)
    monkeypatch.setattr("experiments.spec.missing_packages", lambda: [])
    ws = make_comp("binary")
    out = service.queue_experiment(ws, tracker, {"model": "gpt2row"}, "pretrained")
    assert out["status"] == "blocked" and "pretrained_models" in out["blocked_reasons"][0]
    _allow(ws, pretrained_models="allowed")
    assert service.queue_experiment(ws, tracker, {"model": "gpt2row", "seed": 1}, "ok")["status"] == "queued"
    out = service.queue_experiment(ws, tracker, {"model": "gpt2row", "use_original": True}, "more")
    assert out["status"] == "blocked" and "external_data" in out["blocked_reasons"][0]


def test_gpt2row_gets_a_longer_time_limit(make_comp, tracker):
    daemon = Scheduler(make_comp("binary"), tracker)
    assert daemon._default_seconds({"model": "gpt2row"}) == 28800
    assert daemon._default_seconds({"model": "gpt2row", "n_seeds": 3}) == 86400


def test_heuristic_never_starts_tunes_or_varies_it(make_comp, tracker, monkeypatch):
    from tests.test_gentf import _run
    monkeypatch.setattr("agents.heuristic.neural_available", lambda: True)
    ctx = build_context(make_comp("binary"), tracker)
    ctx.n_train_rows = 600_000
    ctx.experiments = [_run(1, "lgbm", .95), _run(2, "xgb", .949), _run(3, "gpt2row", .96),
                       _run(4, "ensemble", .961) | {"kind": "ensemble"}]
    ctx.best_by_family = {e["model"]: e for e in ctx.experiments[:3]}
    agent = HeuristicAgent()
    proposals = [p for p, _ in agent.candidates(ctx)] + agent.refinements(ctx, 10, set())
    assert len(proposals) > 10 and "seed:lgbm" in {p.arm for p in proposals}
    assert "gpt2row" not in {p.spec.get("model") for p in proposals}


def test_end_to_end_with_the_original_dataset(gpt2, make_comp, tracker, home):
    ws = make_comp("binary")
    create_mock_competition(home / "o" / "m", "binary", n_train=50, n_test=10, original_rows=60)
    _allow(ws, pretrained_models="allowed", external_data="allowed")
    register_original(ws, file=str(home / "o" / "m-original.csv"))
    out = service.queue_experiment(ws, tracker, {"model": "gpt2row", "use_original": True,
                                                 "params": TINY | {"epochs": 1}}, "smoke")
    assert out["resource"] == "cpu"
    result = service.execute(out["experiment_id"], tracker)
    assert result["status"] == "succeeded", result
    assert len(tracker.get_experiment(out["experiment_id"])["fold_scores"]) == 5
    oof = np.load(ws.experiment_dir(out["experiment_id"]) / "oof.npy")
    assert np.nanstd(oof) > 0 and np.nanmin(oof) >= 0 and np.nanmax(oof) <= 1
    assert len(list((gpt2.parent / "gpt2row-original").iterdir())) == 1        # shared by all folds
