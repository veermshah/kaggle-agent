"""Self-written policies: the screen, the child process, the validation of its answers and the adopted variant."""
import json
import os
import subprocess
import sys
import threading
import time
import types
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pytest

from agents import heuristic
from agents.base import Proposal, build_context
from agents.command import CompositeAgent, make_agent
from agents.heuristic import HeuristicAgent
from core.settings import PROJECT_ROOT, load_settings
from evolution import policy as evolved
from evolution import policy_screen
from evolution.policy import (FILES, START_POLICY, EvolvedAgent, PolicyError, PolicyProcess, check_proposal, digest,
                              install, live_dir, rollback, screen_policy)
from evolution.policy_child import decode, encode
from experiments.custom_code import FORBIDDEN_ATTRS, FORBIDDEN_NAMES
from experiments.scheduler import Scheduler
from tests.test_research_loop import _ctx, _exp

HEAD = "from agents.base import Proposal\nfrom agents.heuristic import HeuristicAgent\n"
FAMILIES = [("lgbm", 0.959), ("xgb", 0.958), ("catboost", 0.957), ("linear", 0.92), ("extratrees", 0.94), ("rf", 0.94)]


def _policy(body="pass", top=""):
    """Source of a policy with `body` as the class body and `top` above it."""
    return f"{HEAD}{top}\n\nclass Policy(HeuristicAgent):\n" + "\n".join(f"    {x}" for x in body.splitlines()) + "\n"


def _propose(body, top=""):
    return _policy("def propose(self, ctx, n):\n" + "\n".join(f"    {x}" for x in body.splitlines()), top)


def _variant(folder, source=START_POLICY, memory="nothing yet"):
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in zip(FILES, (source, "Improve the policy.", memory)):
        (folder / name).write_bytes(text.encode())
    return folder


def _problems(source, tmp_path):
    path = tmp_path / "policy.py"
    path.write_bytes(source if isinstance(source, bytes) else source.encode())
    return screen_policy(path)


@pytest.fixture
def loop(home):
    return dict(load_settings()["loop"])


@pytest.fixture
def ctx(loop):
    return _ctx([_exp(i, m, cv, arm=f"baseline:{m}") for i, (m, cv) in enumerate(FAMILIES)], loop)


# The screen

def test_the_starting_policy_and_a_realistic_one_are_clean(tmp_path):
    assert _problems(START_POLICY, tmp_path) == []
    realistic = '''"""Prefers target encodings once the baselines are in."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from agents.base import Proposal, ResearchContext
from agents.heuristic import PRIORS, HeuristicAgent, _arm_type
from experiments.features import RECIPES
from experiments.spec import fingerprint, normalize_spec
from models.neural import NEURAL_FAMILIES
from models.tabular import get_family

PRIORS["te"] = 0.9
WEIGHTS: dict[str, float] = {"te": 1.5, **{f: 0.5 for f in NEURAL_FAMILIES}}


class Memory:
    def __init__(self):
        self._seen = Counter()

    def add(self, arm: str) -> int:
        self._seen[arm] += 1
        return self._seen[arm]


class Policy(HeuristicAgent):
    top_k = 40
    _limit = 5

    def __init__(self, numeric_columns: list[str] | None = None, has_categorical: bool = True):
        super().__init__(numeric_columns, has_categorical)
        self._memory = Memory()

    def candidates(self, ctx: ResearchContext) -> list[tuple[Proposal, float]]:
        out = super().candidates(ctx)
        spread = np.std([e["cv_score"] for e in ctx.succeeded()] or [0.0])
        features = ["count_encoding"]
        features.remove("count_encoding")
        rng = np.random.default_rng(len(ctx.experiments))
        for prop, seconds in out:
            kind = _arm_type(prop.arm)
            prop.priority = WEIGHTS.get(kind, 1.0) * math.log1p(seconds) + float(rng.normal()) * spread
        by_arm: dict[str, list[Any]] = defaultdict(list)
        for prop, _ in out:
            by_arm[prop.arm].append(prop)
        try:
            known = {fingerprint(normalize_spec(p.spec, ctx.task_type)) for p, _ in out}
        except ValueError as exc:
            print(f"skipped: {exc}", len(RECIPES), get_family("lgbm").description)
            known = set()
        match ctx.task_type:
            case "binary" if known:
                self._limit = 6
            case _:
                self._limit = max(self._limit, self._memory.add("x"))
        return sorted(out, key=lambda pair: -pair[0].priority)[:self._limit * self.top_k]
'''
    assert _problems(realistic, tmp_path) == []


# Every one of these got past the feature-module screen, past an earlier version of this one, or was an attempt to.
BYPASSES = {
    # Modules reached through the imports of allowed ones
    "import os": _policy(top="import os"),
    "module imports of a repo module": _policy(top="from agents.heuristic import json"),
    "os through the model registry": _policy(top="from models.tabular import os"),
    "whole repo module": _policy(top="import agents.heuristic as h"),
    "repo module from its package": _policy(top="from agents import heuristic"),
    "unlisted repo module": _policy(top="from core.settings import load_settings"),
    "repo star import": _policy(top="from agents.heuristic import *"),
    "relative import": _policy(top="from . import policy"),
    "sys through statistics": _policy(top="import statistics\nX = statistics.sys"),
    "sys from statistics": _policy(top="from statistics import sys"),
    "sys through collections": _policy(top="import collections\nX = collections._sys.modules"),
    "sys through re": _policy(top="import re\nX = re.enum.sys"),
    "string.Formatter walks attributes": _policy(top="import string\nX = string.Formatter()"),
    "module as a value": _policy(top="import numpy as np\nX = [np]"),
    "module in an f-string": _policy(top="import numpy as np\nX = f'{np}'"),
    "module as a class attribute": _propose("return self.np.load('x')").replace(
        "class Policy(HeuristicAgent):", "class Policy(HeuristicAgent):\n    import numpy as np"),
    "import inside a function": _propose("import numpy as np\nreturn []"),
    "alias that names two modules": _policy(top="import math as m\nimport numpy as m\nX = m.sqrt, m.load"),
    "dotted import": _policy(top="import numpy.lib.format as f"),
    "submodule by name": _policy(top="from numpy import random\nX = random._pickle"),
    "patching a library": _policy(top="import re\nre.compile = print"),
    # numpy and pandas reaching files, addresses and other modules
    "np.load": _policy(top="import numpy as np\nX = np.load('x.npy', allow_pickle=True)"),
    "np.save": _policy(top="from numpy import save"),
    "np.memmap": _policy(top="import numpy as np\nX = np.memmap('x')"),
    "np.fromfile": _policy(top="import numpy as np\nX = np.fromfile('x')"),
    "np.lib": _policy(top="import numpy as np\nX = np.lib.npyio.DataSource()"),
    "np.ctypeslib": _policy(top="import numpy as np\nX = np.ctypeslib.load_library('c', '.')"),
    "np.f2py": _policy(top="import numpy as np\nX = np.f2py.os"),
    "np.distutils": _policy(top="import numpy.distutils"),
    "np.testing": _policy(top="import numpy as np\nX = np.testing.runstring('1', {})"),
    "np.random internals": _policy(top="import numpy as np\nX = np.random._pickle"),
    "ndarray.tofile": _policy(top="import numpy as np\nnp.zeros(3).tofile('x')"),
    "ndarray.dump": _policy(top="import numpy as np\nnp.zeros(3).dump('x')"),
    "ndarray.ctypes": _policy(top="import numpy as np\nX = np.zeros(3).ctypes._ctypes.CDLL"),
    "bit generator ctypes": _policy(top="import numpy as np\nX = np.random.default_rng().bit_generator.ctypes"),
    "ndarray.resize without its check": _policy(top="import numpy as np\nnp.zeros(3).resize(9, refcheck=False)"),
    "array interface": _policy("__array_interface__ = {'shape': (9,), 'typestr': '|u1', 'data': (4096, False)}"),
    "pd.read_csv": _policy(top="import pandas as pd\nX = pd.read_csv('x.csv')"),
    "pd.read_pickle": _policy(top="from pandas import read_pickle"),
    "pd.io": _policy(top="import pandas as pd\nX = pd.io.common.os"),
    "pd.eval": _policy(top="import pandas as pd\nX = pd.eval('1')"),
    "DataFrame.to_csv": _policy(top="import pandas as pd\npd.DataFrame().to_csv('x.csv')"),
    "DataFrame method by name": _policy(top="import pandas as pd\npd.DataFrame().apply('to_pickle', path='x')"),
    "Series method by name": _policy(top="import pandas as pd\npd.Series([1]).agg('to_csv', path_or_buf='x')"),
    "DataFrame.query": _policy(top="import pandas as pd\npd.DataFrame().query('@x.y')"),
    "plot backend imports any module": _policy(top="import pandas as pd\npd.Series([1]).plot(backend='antigravity')"),
    # Attributes and names without writing them as an attribute or a name
    "dunder attribute": _propose("return self.propose.__globals__"),
    "class walk": _policy(top="X = ().__class__.__base__.__subclasses__()"),
    "mro": _policy(top="X = HeuristicAgent.mro()"),
    "getattr": _policy(top="X = getattr(HeuristicAgent, '__glo' + 'bals__')"),
    "vars": _policy(top="X = vars(HeuristicAgent)"),
    "type() builds classes from strings": _policy(top="X = type('X', (), {'__getattr__': print})"),
    "str.format walks attributes": _policy(top="X = '{0.propose.__globals__}'.format(HeuristicAgent)"),
    "str.format as a function": _policy(top="X = list(map(str.format, ['{0.__class__}'], [1]))"),
    "format_map": _policy(top="X = '{a.__class__}'.format_map({'a': 1})"),
    "class pattern": _propose("match self.propose:\n    case object(__globals__=g):\n        return g"),
    "class pattern without dunder": _propose("match (x for x in []):\n    case object(gi_frame=f):\n        return f"),
    "wraps copies attributes by name": _policy(top="import functools\n"
        "functools.update_wrapper(print, HeuristicAgent.propose, assigned=(), updated=('__globals__',))"),
    "wraps from functools": _policy(top="from functools import wraps"),
    "full-width letters": _policy(top="X = ｏｐｅｎ('x')"),
    "full-width underscores": _policy(top="X = HeuristicAgent.＿＿dict＿＿"),
    "global builtins": _propose("global __builtins__\n__builtins__ = {}\nreturn []"),
    "builtins as an argument": _policy(top="def f(__builtins__):\n    return 1"),
    "class cell": _propose("return __class__"),
    "dunder method by assignment": _policy("__getattr__ = print"),
    "traceback through __exit__": _policy(top="class A:\n    def __exit__(self, a, b, tb):\n        return tb"),
    "metaclass": _policy(top="class A(metaclass=print):\n    pass"),
    "private name mangling": _propose("return self.__x"),
    "shadowed builtin": _policy(top="def f(open):\n    return open('x')"),
    "undefined name": _policy(top="X = os"),
    # Frames
    "generator frame": _policy(top="X = (i for i in []).gi_frame.f_back.f_globals"),
    "coroutine": _policy(top="async def f():\n    pass"),
    "traceback frame": _propose("try:\n    1 / 0\nexcept Exception as e:\n    return e.tb_frame.f_builtins"),
    "func_globals": _policy(top="X = HeuristicAgent.propose.func_globals"),
    # Private attributes of other people's objects
    "pandas internals": _policy(top="import pandas as pd\nX = pd.DataFrame()._mgr"),
    "internals under a name of our own": _policy("def _mgr(self):\n    pass",
                                                 "import pandas as pd\nX = pd.Series()._mgr"),
    # Plain dynamic code, files, input
    "open": _policy(top="X = open('x')"),
    "exec": _policy(top="exec('import os')"),
    "eval": _policy(top="X = eval('1')"),
    "compile": _policy(top="X = compile('1', 'x', 'eval')"),
    "__import__": _policy(top="X = __import__('os')"),
    "breakpoint": _policy(top="breakpoint()"),
    "training inside the policy": _policy(top="from models.tabular import get_family\nX = get_family('gpt2row').fit"),
    # The file itself
    "no policy": "x = 1\n",
    "policy without the heuristic": "class Policy:\n    pass\n",
    "own HeuristicAgent": "class HeuristicAgent:\n    pass\n\n\nclass Policy(HeuristicAgent):\n    pass\n",
    "syntax error": "class Policy(:\n",
    "null byte": HEAD.encode() + b"\0",
    "not utf-8": b"# \xff\n" + START_POLICY.encode(),
    "too large": START_POLICY + "#" * policy_screen.MAX_POLICY_BYTES,
}


@pytest.mark.parametrize("name", BYPASSES)
def test_the_screen_refuses(name, tmp_path):
    assert _problems(BYPASSES[name], tmp_path)


def test_an_encoding_cookie_cannot_hide_code(tmp_path):
    """Read as UTF-7 the comment would end and code would follow. Both the screen and the child read UTF-8."""
    cookie = b"# coding: utf-7\n# +AAo-import os\n" + START_POLICY.encode()
    assert "import os" in cookie.decode("utf-7") and _problems(cookie, tmp_path) == []
    tree, _ = policy_screen.screen_source(cookie)
    assert not [n for n in tree.body if getattr(n, "names", None) and n.names[0].name == "os"]


@pytest.mark.parametrize("source", ["x = " + "-" * 60_000 + "1", "x = a" + ".b" * 30_000, "x = " + "(" * 60_000,
                                    "x = 1" + "+1" * 30_000, "x = " + "9" * 60_000],
                         ids=["minus", "attributes", "brackets", "sums", "digits"])
def test_deeply_nested_source_is_refused_and_does_not_crash(source, tmp_path):
    assert _problems(source, tmp_path)


def test_the_lists_only_hold_harmless_names():
    """A listed name must not be a module, and no writer of the installed pandas may be missing from the deny list."""
    for module, names in {**policy_screen.MODULES, **policy_screen.FROM_ONLY}.items():
        found = {n: getattr(import_module(module), n) for n in names if hasattr(import_module(module), n)}
        assert len(found) >= 0.9 * len(names), module
        assert not [n for n, v in found.items() if isinstance(v, types.ModuleType)], module
    harmless = {"to_dict", "to_frame", "to_list", "to_numpy", "to_period", "to_records", "to_timestamp"}
    writers = {a for cls in (pd.DataFrame, pd.Series) for a in dir(cls) if a.startswith("to_")}
    assert writers - harmless <= policy_screen.DENIED_ATTRS
    # Stricter than the screen for feature modules; list.remove stays, as a policy has no files to remove.
    assert FORBIDDEN_NAMES <= policy_screen.FORBIDDEN_BUILTINS
    readers = {a for a in FORBIDDEN_ATTRS if a.startswith("read_")}          # only pandas itself has them
    assert FORBIDDEN_ATTRS - readers - {"remove"} <= policy_screen.DENIED_ATTRS
    assert not readers & policy_screen.MODULES["pandas"]


# Contexts and answers on the wire

def test_values_survive_the_wire_with_their_types():
    value = {"plain": [1, 2.5, None, True, "ü"], 3: "int key", "tuple": (1, (2,)), "f": np.float64(0.1), "nan": np.nan,
             "i": np.int64(7), "inf": -np.inf, "~": "tag as key", "nested": {0: {1: (np.bool_(True),)}}, "set": {1, 2},
             "s": np.str_("x"), "f32": np.float32(0.1)}
    back = decode(json.loads(json.dumps(encode(value))))
    assert repr(back) == repr(value) and type(back["f"]) is np.float64 and type(back["i"]) is np.int64
    array = decode(json.loads(json.dumps(encode(np.arange(4, dtype="int16").reshape(2, 2)))))
    assert array.dtype == "int16" and array.tolist() == [[0, 1], [2, 3]]
    with pytest.raises(TypeError, match="cannot send"):
        encode({"x": object()})


def _item(**changes):
    return {"spec": {"model": "lgbm"}, "hypothesis": "h", "arm": "features:lgbm:x", "priority": 1.0, "parent_id": None,
            **changes}


@pytest.mark.parametrize("item, reason", [
    ("text", "not an object"),
    (_item(hypothesis=""), "hypothesis"), (_item(hypothesis=" \n"), "hypothesis"), (_item(hypothesis=5), "hypothesis"),
    (_item(hypothesis="x" * 5000), "hypothesis"), (_item(hypothesis="\x1b[2J"), "control"),
    (_item(hypothesis="\ud800"), "surrogates"),
    (_item(arm="a b"), "arm"), (_item(arm=""), "arm"), (_item(arm="x\n"), "arm"), (_item(arm=None), "arm"),
    (_item(arm="<script>"), "arm"),
    (_item(priority=float("nan")), "finite"), (_item(priority=float("inf")), "finite"), (_item(priority="1"), "finite"),
    (_item(priority=True), "finite"),
    (_item(parent_id=99), "parent_id"), (_item(parent_id=1.0), "parent_id"), (_item(parent_id=True), "parent_id"),
    (_item(spec=[]), "object"), (_item(spec={"model": "nope"}), "Unknown model"),
    (_item(spec={"kind": "shell"}), "kind"),
    (_item(spec={"model": "lgbm", "surprise": 1}), "Unknown spec"),
    (_item(spec={"model": "lgbm", "features": ["custom:mine"]}), "custom"),
    (_item(spec={"model": "lgbm", "features": ["original_target_stats"]}), "rule decision"),
    (_item(spec={"model": "lgbm", "use_original": True}), "rule decision"),
    (_item(spec={"model": "lgbm", "requires": ["pretrained_models"]}), "rule decision"),
    (_item(spec={"model": "gpt2row"}), "rule decision"),
    (_item(spec={"kind": "ensemble", "method": "stack", "outside": "public"}), "outside"),
    (_item(spec={"model": "lgbm", "params": {"learning_rate": float("nan")}}), "JSON"),
    (_item(spec={"model": "lgbm", "notes": "x" * 30_000}), "larger"),
    (_item(spec={"model": "lgbm", "max_seconds": 10**9}), "scheduler"),
    (_item(spec={"kind": "tune", "model": "lgbm", "timeout": 10**9}), "a search may take"),
    (_item(spec={"model": "xgb", "device": "gpu"}), "resource settings"),
    (_item(spec={"model": "catboost", "params": {"train_dir": "x"}}), "train_dir"),
    (_item(spec={"model": "lgbm", "params": {"forced_splits": "../../secret.json"}}), "forced_splits"),
])
def test_invalid_answers_are_refused(item, reason, ctx):
    with pytest.raises(ValueError, match=reason):
        check_proposal(item, ctx)


def test_permission_for_the_original_dataset_covers_only_that(ctx):
    ctx.has_original = True
    original = _item(spec={"model": "lgbm", "use_original": True, "features": ["original_target_stats"]}, parent_id=2)
    assert check_proposal(original, ctx) == Proposal(original["spec"], "h", "features:lgbm:x", 1.0, 2)
    for spec in ({"kind": "ensemble", "method": "stack", "outside": "public"}, {"model": "gpt2row"}):
        with pytest.raises(ValueError):
            check_proposal(_item(spec=spec), ctx)


# The child process

def test_the_starting_policy_proposes_exactly_what_the_heuristic_does(loop, tmp_path, monkeypatch, make_comp, tracker):
    ws = make_comp("binary", n_train=300)
    base = [_exp(i, m, cv, arm=f"baseline:{m}") for i, (m, cv) in enumerate(FAMILIES)]
    encoded = _exp(6, "lgbm", 0.961, arm="te:lgbm:exact", features=["count_encoding"], improved=True, parent_id=0,
                   fparams={"te_columns": ["distance"]}, params={"learning_rate": np.float64(0.031), "num_leaves": 40})
    odd = [{**e, "cv_std": float("nan"), "train_seconds": np.float64(12.5)} for e in base]
    failed = {**_exp(7, "xgb", None, arm="baseline:xgb"), "status": "failed", "error": "CUDA error"}
    cost = [{**e, "cv_score": 1 - e["cv_score"]} for e in [*base, encoded]]
    contexts = {
        "fresh competition": build_context(ws, tracker),
        "baselines": _ctx(base, loop),
        "encodings": _ctx([*base, encoded], loop, target_stats={0: 0.5, 1: 0.5}, column_types={"numeric": 5}),
        "original allowed": _ctx([*base, encoded], loop, has_original=True),
        "odd numbers": _ctx(odd, loop, n_train_rows=9000, cardinality={"distance": np.int64(900), "class": 3}),
        "long run": _ctx([{**e, "id": i} for i, e in enumerate([*base, encoded] * 30)], loop),
        "regression": _ctx(cost, loop, task_type="regression", metric="rmsle", direction="minimize", n_train_rows=1400,
                           target_stats={"non_negative": True, "skew": 2.5}),
        "multiclass": _ctx(cost, loop, task_type="multiclass", metric="logloss", direction="minimize", has_text=True),
        "failed on the GPU": _ctx(base, loop),
    }
    contexts["failed on the GPU"].experiments = [*base, failed]
    columns = ["distance", "boarding"]
    direct = HeuristicAgent(columns, False)
    with PolicyProcess(_variant(tmp_path / "v0"), numeric_columns=columns, has_categorical=False) as child:
        for neural in (False, True):        # the parent answers whether a GPU is there, never the child
            monkeypatch.setattr(heuristic, "neural_available", lambda: neural)
            for name, context in contexts.items():
                for n in (1, 3, 25):
                    expected = direct.propose(context, n)
                    assert child.propose(context, n) == expected and child.dropped == [], (name, n)
                    assert expected or name == "fresh competition"
        # Published predictions are kept from a policy, so its slots go to ideas it may use.
        outside = _ctx(base, loop, outside="public")
        assert child.propose(outside, 25) == direct.propose(_ctx(base, loop), 25)
        assert outside.outside == "public"


MISBEHAVING = _propose('''
what = ctx.competition
self.calls = 1 if self.calls is None else self.calls + 1
good = Proposal({"model": "lgbm", "params": {"num_leaves": np.int64(31)}}, "h", "x:lgbm", np.float32(1.5))
if what == "print":
    print('{"ok": true, "proposals": []}')
    print("x" * 200_000)
if what == "raise":
    raise ValueError("planned failure")
if what == "import":
    return [good, Proposal({}, str(ctx.metric_obj.fn), "x")]
if what == "big":
    return [Proposal({"model": "lgbm", "notes": "x" * 2_000_000}, "h", "x")]
if what == "number":
    return 5
if what == "mixed":
    bad = Proposal({"model": "lgbm", "features": ["custom:mine"]}, "h", "x")
    return ["text", bad, Proposal({"model": "lgbm", 1: 2}, "h", "x"), Proposal({"model": self}, "h", "x"), good]
if what == "many":
    return [good] * 5000
if what == "loop":
    while True:
        pass
if what == "c loop":
    return [10 ** 10 ** 10]
if what == "calls":
    return [Proposal({"model": "lgbm", "seed": self.calls}, "h", "x")]
return [good]''', "import numpy as np").replace("def propose", "calls = None\n\n    def propose")


def test_a_misbehaving_policy_only_harms_itself(ctx, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("SOME_API_KEY", "hunter2")
    folder = _variant(tmp_path / "bad", MISBEHAVING)

    def ask(process, what, n=3):
        ctx.competition = what
        return process.propose(ctx, n)

    with PolicyProcess(folder, timeout=20) as child:
        info = psutil.Process(child._memory.pid)
        if sys.platform == "win32":
            assert info.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
        else:
            assert info.nice() >= 10
        good = ask(child, "print")
        assert good == [Proposal({"model": "lgbm", "params": {"num_leaves": 31}}, "h", "x:lgbm", 1.5)]
        with pytest.raises(PolicyError, match="planned failure") as error:
            ask(child, "raise")
        assert 'raise ValueError("planned failure")' in str(error.value)        # the editor sees the line
        with pytest.raises(PolicyError, match="must return a list"):
            ask(child, "number")
        with pytest.raises(PolicyError, match="bytes, more than"):
            ask(child, "big")
        assert ask(child, "mixed") == good and len(child.dropped) == 4
        assert "custom features" in caplog.text
        assert ask(child, "many") == good * 3 and "more than the 3" in child.dropped[-1]
        assert ask(child, "calls")[0].spec["seed"] == 7                          # it remembers earlier rounds
        ctx.loop["odd"] = object()
        with pytest.raises(PolicyError, match="cannot be sent"):
            ask(child, "good")
        del ctx.loop["odd"]
        child.timeout = 1
        started = time.time()
        with pytest.raises(PolicyError, match="more than 1 s"):
            ask(child, "loop")
        assert time.time() - started < 8 and not child.alive and not info.is_running()
        with pytest.raises(PolicyError, match="not running"):
            ask(child, "good")


def test_ordinary_library_code_works_inside_the_limits(ctx, tmp_path):
    """numpy and pandas import parts of themselves on first use, which must not trip over the policy's builtins."""
    source = _propose('''
x = np.array([e["cv_score"] for e in ctx.succeeded()])
found = [x.mean(), x.std(), x.sum(), x.max(), np.median(x), np.quantile(x, 0.3), np.linalg.norm(x), x.astype(str).size,
         np.polyfit(np.arange(len(x)), x, 1)[0], np.random.default_rng(0).choice(x), statistics.fmean(x), str(x),
         np.linalg.lstsq(np.stack([x, x * x]).T, x)[0][0], np.random.default_rng().normal(), repr(x[0]),
         x.view("i8")[0]]
table = pd.DataFrame(ctx.experiments)
found += [table.groupby("model")["cv_score"].mean().max(), table.sort_values("cv_score").iloc[0]["model"],
          table["cv_score"].rolling(2).mean().max(), str(table.describe()), pd.cut(table["cv_score"], 3).nunique(),
          table.merge(table, on="id").shape[0], pd.Series(["2026-01-01"]).astype("datetime64[ns]").dt.year[0]]
found += [namedtuple("Row", "a b")(1, 2)._asdict(), re.sub("a", "b", "aa"), Counter("abc").most_common(1)]
return [Proposal({"model": "lgbm", "seed": len(found)}, "Everything ran.", "x")]''',
                      "import re\nimport statistics\nfrom collections import Counter, namedtuple\n\n"
                      "import numpy as np\nimport pandas as pd")
    with PolicyProcess(_variant(tmp_path / "v", source)) as child:
        assert child.propose(ctx, 1)[0].spec["seed"] == 26


def test_memory_and_stuck_c_code_are_stopped(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(evolved, "MEMORY_LIMIT", 400 * 2**20)
    ctx.competition = "c loop"
    with PolicyProcess(_variant(tmp_path / "bad", MISBEHAVING), timeout=1) as child:
        with pytest.raises(PolicyError, match="more than"):
            child.propose(ctx, 1)
        assert not child.alive
    hungry = _propose("x = [0] * 10**8\nwhile x:\n    pass")
    with PolicyProcess(_variant(tmp_path / "hungry", hungry), timeout=20) as child:
        with pytest.raises(PolicyError, match="GB of memory"):
            child.propose(ctx, 1)


def test_a_policy_that_does_not_start(tmp_path, home):
    with pytest.raises(PolicyError, match="screen refused.*line 3: import of 'os'"):
        PolicyProcess(_variant(tmp_path / "a", _policy(top="import os")))
    with pytest.raises(PolicyError, match="ZeroDivisionError"):
        PolicyProcess(_variant(tmp_path / "b", _policy(top="X = 1 / 0")))
    with pytest.raises(PolicyError, match="cannot read policy.py"):
        PolicyProcess(tmp_path / "missing")
    folder = _variant(tmp_path / "c")
    with pytest.raises(PolicyError, match="changed since"):
        PolicyProcess(folder, expected="0" * 64)


def _in_child(code):
    script = ("from evolution.policy_child import *\nimport json, os, socket, subprocess, sys\n"
              "import evolution.policy_screen\n" + code)
    return subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "SOME_API_KEY": "hunter2"})


def test_the_child_holds_even_when_the_screen_is_bypassed(tmp_path):
    """The second layer on its own: no screen here, only the hook, the namespace and the child's own screening."""
    target = tmp_path / "x"
    done = _in_child(f'''
import io, shutil, tempfile, numpy as np, pandas as pd, ctypes
tries = {{
    "write": lambda: open({str(target)!r}, "w"), "read": lambda: open({str(PROJECT_ROOT / "README.md")!r}),
    "os.open": lambda: os.open({str(target)!r}, os.O_CREAT | os.O_WRONLY), "code": lambda: open("main.py", "a"),
    "np.save": lambda: np.save({str(target)!r}, np.zeros(2)), "tofile": lambda: np.zeros(2).tofile({str(target)!r}),
    "memmap": lambda: np.memmap({str(target)!r}, mode="w+", shape=3),
    "csv": lambda: pd.DataFrame({{"a": [1]}}).to_csv({str(target)!r}), "system": lambda: os.system("echo hi"),
    "popen": lambda: subprocess.run([sys.executable, "-V"]),
    "socket": lambda: socket.create_connection(("127.0.0.1", 9)),
    "mkdir": lambda: os.mkdir({str(target)!r}), "remove": lambda: os.remove("README.md"),
    "listdir": lambda: os.listdir({str(tmp_path)!r}), "dll": lambda: ctypes.CDLL("kernel32"),
    "resolve": lambda: socket.getaddrinfo("localhost", 80)}}
harden()
out = {{"env": len(os.environ)}}
for name, f in tries.items():
    try:
        f()
        out[name] = "done"
    except PermissionError as exc:
        out[name] = "refused" if "a policy may not" in str(exc) else str(exc)
space = namespace()
for name, code in {{"builtin": "open", "import": "import os", "from": "from agents.heuristic import json",
                    "listed": "import math\\nfrom agents.heuristic import HeuristicAgent"}}.items():
    try:
        exec(code, dict(space))
        out[name] = "done"
    except (NameError, ImportError):
        out[name] = "refused"
try:
    Runner().load(base64.b64encode(b"import os").decode(), [], True)
except ValueError as exc:
    out["screened again"] = str(exc)
import wave                     # a late import of ordinary code still works
print(json.dumps(out))
''')
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out.pop("env") == 0 and "screen refused" in out.pop("screened again") and out.pop("listed") == "done"
    assert set(out.values()) == {"refused"}, out
    assert not target.exists()


def test_the_child_ends_itself_when_nobody_else_would():
    """The parent was killed while the policy ran code that never gives the interpreter back."""
    started = time.time()
    done = _in_child("""
class Stuck:
    def run(self):
        return 10 ** 10 ** 10
answer(Stuck(), b'{"op": "run", "limit": 0.5}')
""")
    assert done.returncode != 0 and "Timeout" in done.stderr and time.time() - started < 30


def test_the_child_gets_no_secrets_and_ends_with_its_parent(tmp_path, home, monkeypatch):
    seen = {}
    real = subprocess.Popen
    monkeypatch.setenv("SOME_API_KEY", "hunter2")
    monkeypatch.setattr(evolved.subprocess, "Popen", lambda *a, **k: seen.update(k) or real(*a, **k))
    child = PolicyProcess(_variant(tmp_path / "v0"))
    assert "hunter2" not in seen["env"].values() and seen["env"]["KAGGLE_AGENT_NO_DOTENV"] == "1"
    process = psutil.Process(child._memory.pid)
    child._proc.stdin.close()               # what the child sees when the parent is gone
    process.wait(timeout=10)
    child.close()
    child.close()
    child = PolicyProcess(_variant(tmp_path / "v0"))
    process = psutil.Process(child._memory.pid)
    del child                               # nobody closed it
    process.wait(timeout=10)


def test_the_file_may_change_while_the_policy_starts(ctx, tmp_path, monkeypatch):
    """The bytes that were screened are the ones that run, whatever happens to the file in between."""
    folder = _variant(tmp_path / "v0")
    pinned, real = digest(folder), PolicyProcess._start

    def swap(self):
        (folder / "policy.py").write_text(_policy(top="import os\nos.abort()"))
        real(self)

    monkeypatch.setattr(PolicyProcess, "_start", swap)
    with PolicyProcess(folder, expected=pinned) as child:
        assert child.propose(ctx, 3) == HeuristicAgent().propose(ctx, 3)


# The adopted variant

SEEDED = _propose("return [Proposal({'model': 'linear', 'seed': 77}, 'A linear model.', 'evolved:linear')]")


def test_install_pins_and_rollback_restores(home, tmp_path):
    live = live_dir()
    assert live == home / "workspaces" / "evolution" / "live"
    with pytest.raises(PolicyError, match="no earlier policy"):
        rollback()
    a, b, c = (_variant(tmp_path / x, memory=x) for x in "abc")
    pin = install(a, {"id": 3})
    assert pin["sha256"] == digest(a) == digest(live) and json.loads((live / "live.json").read_text())["id"] == 3
    with pytest.raises(PolicyError, match="no earlier policy"):
        rollback()
    install(b)
    install(c)
    assert digest(live) == digest(c)
    assert rollback()["sha256"] == digest(b) == digest(live)
    assert rollback()["sha256"] == digest(c) == digest(live)
    with pytest.raises(PolicyError, match="screen refused"):
        install(_variant(tmp_path / "bad", _policy(top="import os")))
    (tmp_path / "a" / "memory.md").unlink()
    with pytest.raises(PolicyError, match="cannot read memory.md"):
        install(a)
    (live.with_name("live.previous") / "policy.py").write_text("changed")
    with pytest.raises(PolicyError, match="changed since"):
        rollback()
    assert digest(live) == digest(c) and sorted(p.name for p in live.parent.iterdir()) == ["live", "live.previous"]


def test_a_failed_install_leaves_the_live_policy_alone(home, tmp_path, monkeypatch):
    a, b, c = (_variant(tmp_path / x, memory=x) for x in "abc")
    install(a)
    install(b)
    real = os.rename

    def broken(src, dst):
        if Path(dst) == live_dir() and "live.new" in str(src):
            raise OSError("disk trouble")
        real(src, dst)

    monkeypatch.setattr(evolved.os, "rename", broken)
    with pytest.raises(OSError, match="disk trouble"):
        install(c)
    with pytest.raises(OSError, match="disk trouble"):
        rollback()
    assert digest(live_dir()) == digest(b) and digest(live_dir().with_name("live.previous")) == digest(a)


def test_installing_works_while_the_files_are_being_read(home, tmp_path):
    """Windows does not rename a folder with an open file in it."""
    a, b = _variant(tmp_path / "a", memory="a" * 5000), _variant(tmp_path / "b", SEEDED, memory="b" * 5000)
    install(a)
    reads, stop = [], threading.Event()

    def read():
        while not stop.is_set():
            try:
                reads.append(digest(live_dir()))
            except PolicyError:
                pass

    reader = threading.Thread(target=read)
    reader.start()
    try:
        for i in range(10):
            install((a, b)[i % 2])
            assert digest(live_dir()) == digest((a, b)[i % 2])
    finally:
        stop.set()
        reader.join()
    assert reads


def test_evolved_agent_follows_the_pin_and_refuses_edited_files(ctx, home, tmp_path):
    agent = EvolvedAgent()
    with pytest.raises(PolicyError, match="no policy has been adopted"):
        agent.propose(ctx, 2)
    install(_variant(tmp_path / "a"))
    assert agent.propose(ctx, 2) == HeuristicAgent().propose(ctx, 2)
    first = agent._process
    agent.propose(ctx, 2)
    assert agent._process is first                          # one process for many rounds
    install(_variant(tmp_path / "b", SEEDED))
    assert [p.arm for p in agent.propose(ctx, 2)] == ["evolved:linear"] and not first.alive
    second = agent._process
    with open(live_dir() / "improve.md", "a") as f:         # any of the three files counts
        f.write("!")
    with pytest.raises(PolicyError, match="changed since"):
        agent.propose(ctx, 2)
    assert not second.alive


def _use_evolved(ws, **agent):
    cfg = ws.load_config()
    cfg["agent"] = {"type": "evolved", **agent}
    ws.save_config(cfg)


def test_make_agent_only_uses_the_policy_when_asked(make_comp, tracker, tmp_path):
    ws = make_comp("binary", n_train=300)
    install(_variant(tmp_path / "v", SEEDED))
    plain = make_agent(ws)
    assert type(plain) is HeuristicAgent
    _use_evolved(ws, timeout=33)
    agent = make_agent(ws)
    assert isinstance(agent, CompositeAgent) and agent.name == "evolved+heuristic" and agent.primary.timeout == 33
    assert agent.primary.numeric_columns == plain.numeric_columns == ws.load_config()["features"]["numeric"]
    assert agent.primary.has_categorical == plain.has_categorical
    context = build_context(ws, tracker)
    assert [p.arm for p in agent.propose(context, 3)] == ["evolved:linear", *(
        p.arm for p in plain.propose(context, 2))]          # the heuristic fills the free slots
    (live_dir() / "policy.py").write_text("import os")
    assert agent.propose(context, 3) == plain.propose(context, 3) and "changed since" in agent.last_error
    agent.primary.close()


def test_the_scheduler_runs_what_the_policy_proposes(make_comp, tracker, tmp_path):
    ws = make_comp("binary", n_train=300)
    install(_variant(tmp_path / "v", SEEDED))
    _use_evolved(ws)
    cfg = ws.load_config()
    cfg["loop"] = {"proposals_per_round": 1}
    ws.save_config(cfg)
    result = Scheduler(ws, tracker, max_experiments=1, poll_seconds=0.2).run()
    (exp,) = tracker.list_experiments(ws.slug, "succeeded")
    assert result["dispatched"] == 1 and (exp["arm"], exp["proposed_by"]) == ("evolved:linear", "evolved+heuristic")
    assert exp["spec"]["seed"] == 77
    assert json.loads((ws.root / "daemon.json").read_text())["agent"] == "evolved+heuristic"
    # The policy now repeats itself, and later its file is edited: the built-in strategy goes on both times.
    scheduler = Scheduler(ws, tracker, poll_seconds=0.2)
    assert scheduler.propose() == 1
    (live_dir() / "policy.py").write_text(START_POLICY)
    assert scheduler.propose() == 1 and "changed since" in scheduler.agent.last_error
    arms = {e["arm"].split(":")[0] for e in tracker.list_experiments(ws.slug, "queued")}
    assert arms == {"baseline"}
