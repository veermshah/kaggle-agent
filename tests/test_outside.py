"""Outside prediction sets: what registering checks, and how a stack uses them."""
import json

import numpy as np
import pytest
from scipy.special import expit, logit

from core.compliance import ComplianceError
from experiments import outside, service
from experiments.blending import fit_linear
from experiments.spec import SpecError, normalize_spec
from experiments.trainer import load_context
from publishing.wording import describe


@pytest.fixture
def comp(make_comp, tracker, tmp_path):
    ws = make_comp("binary")
    config = ws.load_config()
    config["rules"]["external_data"] = "allowed"
    ws.save_config(config)
    ctx = load_context(ws)
    rng = np.random.default_rng(0)
    n, m = len(ctx.data.y), len(ctx.data.test)
    signal = 1.5 * (2 * ctx.data.y - 1)

    def files(name, noise=2.0, oof=None, test=None):
        oof = signal + rng.normal(size=n) * noise if oof is None else oof
        test = 1.5 * rng.choice([-1, 1], m) + rng.normal(size=m) * noise if test is None else test
        np.save(tmp_path / f"{name}_oof.npy", oof)
        np.save(tmp_path / f"{name}_test.npy", test)
        return {"name": name, "oof": f"{name}_oof.npy", "test": f"{name}_test.npy", "source": f"someone/{name}",
                "licence": "CC0-1.0"}

    def register(members, name="bank", **kw):
        path = tmp_path / "members.json"
        path.write_text(json.dumps(members))
        return outside.register(ws, name, path, **kw)

    ids = []
    for seed in (1, 2):
        q = service.queue_experiment(ws, tracker, {"model": "lgbm", "seed": seed, "params": {"n_estimators": 40}}, "s")
        service.execute(q["experiment_id"], tracker)
        ids.append(q["experiment_id"])
    return ws, ctx, files, register, ids


def test_register_keeps_good_members_and_says_why_others_go(comp):
    ws, ctx, files, register, _ = comp
    good = files("good")
    n, m = len(ctx.data.y), len(ctx.data.test)
    a = np.random.default_rng(5).normal(size=n) + 1.5 * (2 * ctx.data.y - 1)
    t = np.random.default_rng(6).normal(size=m)
    members = [good, files("first", oof=a, test=t * a.std()), files("copy", oof=a + 1e-6, test=t * a.std()),
               files("probabilities", oof=expit(a[::1] * 0.5 + np.random.default_rng(7).normal(size=n)), test=expit(t)),
               files("short", oof=a[:-1]), files("holes", oof=np.where(np.arange(n) == 3, np.nan, a)),
               files("shifted", test=t + 9)]
    out = register(members)
    dropped = {d["name"]: d["why"] for d in out["dropped"]}
    assert {"short", "holes", "shifted"} <= set(dropped) and len({"first", "copy"} & set(dropped)) == 1
    bank = outside.load(ws, "bank")
    assert bank.oof.shape == (n, len(bank.names)) and "good" in bank.names and "probabilities" in bank.names
    assert bank.manifest["members"][0]["licence"] == "CC0-1.0"
    with pytest.raises(ValueError, match="already"):
        register(members)


def test_register_needs_a_source_and_a_licence_and_permission(comp):
    ws, _, files, register, _ = comp
    with pytest.raises(ValueError, match="licence"):
        register([{**files("a"), "licence": ""}])
    with pytest.raises(ValueError, match="name"):
        register([files("a")], name="../up")
    config = ws.load_config()
    config["rules"]["external_data"] = "unknown"
    ws.save_config(config)
    with pytest.raises(ComplianceError):
        register([files("a")])


def test_a_stack_uses_the_outside_members(comp, tracker):
    ws, ctx, files, register, ids = comp
    register([files(f"m{i}", noise=1.0) for i in range(3)])
    spec = {"kind": "ensemble", "method": "stack", "members": ids}
    scores = {}
    for name, extra in (("own", {}), ("wide", {"outside": "bank"})):
        q = service.queue_experiment(ws, tracker, {**spec, **extra}, "stack")
        assert service.execute(q["experiment_id"], tracker)["status"] == "succeeded"
        e = tracker.get_experiment(q["experiment_id"])
        scores[name] = e["cv_score"]
        assert (e["holdout_score"] is not None) == bool(len(ctx.holdout_idx))
        pred = np.load(ws.experiment_dir(e["id"]) / "test.npy")
        assert pred.shape == (len(ctx.data.test),) and np.isfinite(pred).all()
        if extra:
            assert {"outside:m0", "outside:m1", "outside:m2"} <= set(e["params"]["weights"])
    assert scores["wide"] > scores["own"]


def test_an_outside_stack_is_blocked_without_permission(comp, tracker):
    ws, _, files, register, ids = comp
    register([files("a")])
    config = ws.load_config()
    config["rules"]["external_data"] = "forbidden"
    ws.save_config(config)
    q = service.queue_experiment(ws, tracker, {"kind": "ensemble", "method": "stack", "members": ids,
                                               "outside": "bank"}, "stack")
    assert q["status"] == "blocked"


def test_spec_rules():
    plain = {"kind": "ensemble", "method": "stack", "members": [1, 2]}
    assert normalize_spec({**plain, "outside": "bank"})["requires"] == ["external_data"]
    assert "outside" not in normalize_spec({**plain, "outside": None})
    for bad in ({"method": "mean", "outside": "bank"}, {"outside": "../up"}):
        with pytest.raises(SpecError):
            normalize_spec({**plain, **bad})
    with pytest.raises(SpecError):
        normalize_spec({"model": "lgbm", "outside": "bank"})


def test_the_public_page_says_when_others_models_are_used():
    assert "public" in describe("ensemble", "ensemble", "succeeded", outside=True)
    assert "public" not in describe("ensemble", "ensemble", "succeeded")


def test_logistic_fit_is_the_same_in_blocks(monkeypatch):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    X = logit(np.clip(expit((2 * y - 1)[:, None] + rng.normal(size=(3000, 4))), 1e-6, 1 - 1e-6))
    whole = fit_linear("binary", X, y, 1e-4)
    monkeypatch.setattr("experiments.blending.BLOCK_ROWS", 700)
    np.testing.assert_allclose(fit_linear("binary", X, y, 1e-4), whole, atol=1e-8)


def test_the_loop_stacks_with_the_set_chosen_for_it(comp, tracker):
    from agents.base import build_context
    from agents.heuristic import HeuristicAgent
    ws, _, files, register, ids = comp

    def stacks():
        ctx = build_context(ws, tracker)
        props = HeuristicAgent._ensemble_proposals(ctx, ctx.experiments[0], 0)
        return {p.arm: p.spec.get("outside") for p in props if p.spec["method"] == "stack"}
    register([files("a")])
    assert stacks() == {"stack:linear": None}                   # registering a set does not put it to use
    with pytest.raises(ValueError, match="No outside set"):
        outside.use(ws, "missing")
    outside.use(ws, "bank")
    assert stacks() == {"stack:linear": None, "stack:outside": "bank"}      # our own models alone stay an option
    config = ws.load_config()
    ws.save_config({**config, "rules": {**config["rules"], "external_data": "forbidden"}})
    assert stacks() == {"stack:linear": None}
    ws.save_config(config)
    outside.use(ws, None)
    assert stacks() == {"stack:linear": None} and not ws.load_config().get("loop")


def test_only_a_person_chooses_the_set_on_the_command_line(comp, monkeypatch):
    import main
    ws, _, files, register, _ = comp
    register([files("a")])
    assert main.run(["outside", "use", "-c", ws.slug, "--name", "bank"])[0] == 0
    assert ws.load_config()["loop"]["outside"] == "bank"
    assert main.run(["outside", "list", "-c", ws.slug])[1]["result"][0]["in_use"]
    monkeypatch.setenv("KAGGLE_AGENT_ROLE", "agent")
    assert main.run(["outside", "use", "-c", ws.slug, "--name", "none"])[0] != 0
    assert ws.load_config()["loop"]["outside"] == "bank"
