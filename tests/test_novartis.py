"""Novartis breast cancer solver, on synthetic patients only."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from solvers.novartis import build_notebook, evaluate, pipeline
from solvers.novartis.features import (COMPACT, EVENT, ID, INTERVAL, MEASURED, STUDY, TABLES, TIME, build_features,
                                       model_columns, recency)
from solvers.novartis.models import (ClinicalScore, CoxLoss, HorizonTrees, MartingaleForest, PairLoss, Prep, Ridge,
                                     StudentAFT, SurvivalForest, XGBSurvival, c_index, comparable, nelson_aalen,
                                     rank_score)


def fake_patients(n, seed=0, study=None, labels=True):
    """Patient table and visit tables. Risk rises with site1 and ECOG, falls with age; about half are censored."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({ID: [f"{seed:04x}{i:012x}" for i in range(n)], STUDY: 2 if study is None else study})
    for c, k in (("ETHNIC", 3), ("MENOSTAT", 2), ("AGEGROUP", 5), ("STAGEINIT", 8), ("STAGEBSL", 8), ("HISTGRAD", 3)):
        d[c] = rng.integers(1, k + 1, n)
    d["STAGEINITDAY"] = -rng.integers(1, 5000, n) - 0.5
    for c in ["META", "LOC", *(f"METALOC{k}" for k in range(1, 7)), *(f"RECSTATUS{k}" for k in range(1, 4)),
              *(f"THERAPY{k}" for k in range(1, 6))]:
        d[c] = rng.integers(0, 2, n)
    d["AEACNRIB"] = rng.choice([1, 2, np.nan], n)
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        d[c] = rng.poisson(1, n)
    d.loc[rng.random(n) < 0.1, "HISTGRAD"] = 99
    frail = rng.integers(0, 3, n)
    tables = {}
    for name, (day, cols) in TABLES.items():
        prior = name.startswith("Prior")
        k = rng.integers(0 if prior else 1, 4, n)
        k[0] = 0                                                                    # one patient has no visits at all
        who = np.repeat(np.arange(n), k)
        t = pd.DataFrame({ID: d[ID].to_numpy()[who]})
        t[day] = -rng.integers(1, 3000, len(who)) - 0.5 if prior else rng.integers(-5, 100, len(who))
        for c in cols:
            t[c] = frail[who] if c == "ECOG" else (t[day] + 60 if c.endswith("ENDDAY") else
                                                   rng.integers(1, 4, len(who)) if prior else rng.uniform(50, 100, len(who)))
            t.loc[rng.random(len(who)) < 0.1, c] = np.nan
        tables[name] = t
    if labels:
        risk = 1.0 * d["METALOC1"] + 0.8 * frail - 0.3 * d["AGEGROUP"]
        event = rng.exponential(600 * np.exp(-risk + risk.mean()))
        cens = rng.exponential(900, n)
        d[EVENT], d[TIME] = (event <= cens).astype(int), 100 + np.floor(np.minimum(event, cens))
    return d, tables


def write_split(root, split, d, tables, skip=()):
    (root / split).mkdir(parents=True)
    d.to_csv(root / f"{split}.csv", index=False)
    for name, t in tables.items():
        if name not in skip:
            t.to_csv(root / split / f"{name}.csv", index=False)


def quick_members():
    return {"cat_compact": (lambda: HorizonTrees(rounds=8, horizons=(300, 600), threads=1), "compact"),
            "pair_linear": (lambda: Ridge("pair", 0.6), "compact+measured+interval"),
            "student_linear": (lambda: StudentAFT(0.6), "compact+measured+interval"),
            "aft_compact": (lambda: XGBSurvival("aft", rounds=10, seeds=(0,), threads=1), "compact"),
            "student_kernel": (lambda: StudentAFT(0.015, "poly2"), "compact+interval"),
            "clinical": (ClinicalScore, "wide")}


def test_c_index_follows_the_competition_rules():
    t, e = [100, 100, 200, 300, 300], [1, 0, 1, 1, 1]
    # pairs: 0 before 1 (censored that day), 2, 3, 4; and 2 before 3, 4. The two events on day 300 do not count.
    assert comparable(t, e).sum() == 6
    assert c_index(t, e, [5, 4, 3, 2, 1]) == 1.0
    assert c_index(t, e, [1, 2, 3, 4, 5]) == 0.0
    assert c_index(t, e, [0] * 5) == 0.5


@pytest.mark.parametrize("loss", [CoxLoss, PairLoss])
def test_loss_gradients_match_finite_differences(loss):
    rng = np.random.default_rng(0)
    t, e, s = rng.integers(1, 12, 30), rng.integers(0, 2, 30), rng.normal(size=30)       # many tied times
    f = loss(t, e)
    num = [(f(s + 1e-5 * u)[0] - f(s - 1e-5 * u)[0]) / 2e-5 for u in np.eye(30)]
    np.testing.assert_allclose(f(s)[1], num, atol=1e-7)


def test_student_objective_matches_scipy_and_finite_differences():
    rng = np.random.default_rng(0)
    P, y, e = rng.normal(size=(30, 3)), rng.normal(6, 2, 30), rng.integers(0, 2, 30).astype(bool)
    f, th = StudentAFT(l2=0.3).objective(P, y, e), np.array([0.4, -0.2, 0.1, 5.5, 0.3])
    z = (y - 5.5 + P @ th[:3]) / np.exp(0.3)
    want = -np.where(e, student_t.logpdf(z, 2) - 0.3, student_t.logsf(z, 2)).mean() + 0.15 * th[:3] @ th[:3]
    assert f(th)[0] == pytest.approx(want)
    num = [(f(th + 1e-5 * u)[0] - f(th - 1e-5 * u)[0]) / 2e-5 for u in np.eye(5)]
    np.testing.assert_allclose(f(th)[1], num, atol=1e-7)


def test_nelson_aalen_by_hand():
    np.testing.assert_allclose(nelson_aalen([1, 2, 2, 3], [1, 1, 0, 1], [0, 1, 2, 9]), [0, 1 / 4, 7 / 12, 19 / 12])


def test_recency_and_prep():
    np.testing.assert_allclose(recency([0, 365, np.nan], 365), [1, 0.5, 0])
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [0.0, 0.0, 0.0], "c": [np.nan] * 3})
    assert np.isfinite(Prep().fit(X)(X)).all()


def test_features_ignore_labels_row_order_and_the_other_patients():
    d, tabs = fake_patients(60)
    X, groups = build_features(d, tabs)
    assert set(groups) == set(X) and set(COMPACT + MEASURED + INTERVAL) <= set(X)
    assert not np.isinf(X.to_numpy(float)).any()
    Y, _ = build_features(d.drop(columns=[TIME, EVENT]).iloc[::-1], {k: t.iloc[::-1] for k, t in tabs.items()})
    pd.testing.assert_frame_equal(X, Y.loc[X.index], check_exact=False)
    one, _ = build_features(d.iloc[[7]], {k: t[t[ID] == d[ID][7]] for k, t in tabs.items()})
    pd.testing.assert_frame_equal(X.iloc[[7]], one, check_exact=False)


def test_time_from_diagnosis_to_relapse_counts_only_for_relapsed_patients():
    d, tabs = fake_patients(6)
    d = d.assign(STAGEINIT=[2, 2, 2, 2, 8, np.nan], STAGEINITDAY=[-365.25, -4 * 365.25, -10 * 365.25, -30 * 365.25, -10, -400])
    X, _ = build_features(d, tabs)
    np.testing.assert_allclose(X["relapse_years"], [1, 4, 10, 20, 0, 400 / 365.25])        # capped at 20
    assert list(X["relapse_2y"]) == [1, 0, 0, 0, 0, 0] and list(X["relapse_5y"]) == [1, 1, 0, 0, 0, 0]


def test_visits_after_day_99_are_never_used():
    d, tabs = fake_patients(20)
    late = tabs["ECOG"].assign(ECOGDAY=150.0, ECOG=4.0)
    X, _ = build_features(d, tabs)
    Y, _ = build_features(d, {**tabs, "ECOG": pd.concat([tabs["ECOG"], late])})
    cols = ["ecog_base", "ecog_last", "ecog_mean", "ecog_max"]
    pd.testing.assert_frame_equal(X[cols], Y[cols])


def test_columns_a_trial_records_differently_stay_out_of_the_models():
    X, groups = build_features(*fake_patients(200))
    used = model_columns(X, groups)
    assert used and not {groups[c] for c in used} & {"schedule", "intensity"}


@pytest.mark.parametrize("make", [
    lambda: Ridge("cox", 1.0), lambda: Ridge("pair", 0.3), lambda: Ridge("cox", 0.01, "poly2", 0.8),
    lambda: StudentAFT(1.0), lambda: StudentAFT(0.015, "poly2"),
    lambda: XGBSurvival("cox", rounds=40, seeds=(0,), threads=1),
    lambda: XGBSurvival("aft", rounds=60, seeds=(0,), threads=1),
    lambda: MartingaleForest(60, 10, threads=1), lambda: SurvivalForest(40, 15, threads=1),
    lambda: HorizonTrees("lgb", (300, 600), rounds=40, threads=1),
    lambda: HorizonTrees("cat", (300, 600), rounds=30, threads=1)])
def test_every_model_ranks_new_patients(make):
    d, tabs = fake_patients(500, seed=3)
    X, groups = build_features(d, tabs)
    X, t, e = X[model_columns(X, groups)], d[TIME].to_numpy(), d[EVENT].to_numpy()
    risk = make().fit(X[:350], t[:350], e[:350]).predict(X[350:])
    assert c_index(t[350:], e[350:], risk) > 0.6


def test_folds_and_paired_comparison():
    rng = np.random.default_rng(0)
    t, e = rng.integers(100, 900, 200), rng.integers(0, 2, 200)
    splits = evaluate.folds(t, e, 5, 2)
    for r in (0, 5):
        assert sorted(np.concatenate([va for _, va in splits[r:r + 5]])) == list(range(200))
        events = [e[va].sum() for _, va in splits[r:r + 5]]
        assert max(events) - min(events) <= 4
    pairs = evaluate.Pairs(t, e, splits)
    noise, good = rng.normal(size=(10, 200)), np.tile(-t.astype(float), (10, 1))
    va = splits[3][1]
    assert pairs.by_fold(noise)[3] == pytest.approx(c_index(t[va], e[va], noise[3, va]))
    r = evaluate.compare(pairs, noise, good, 50)
    assert r["b"] > 0.99 and r["lo"] > 0 and r["wins"] == 10


def test_stress_changes_touch_only_a_copy():
    d, tabs = fake_patients(80)
    X, groups = build_features(d, tabs)
    before = X.copy()
    for change in evaluate.stress_changes(groups).values():
        assert change(X, np.random.default_rng(0)).shape == X.shape
    pd.testing.assert_frame_equal(X, before)


def test_submission_from_a_folder_like_the_hidden_test(tmp_path):
    """Two studies, a missing table, an empty table, extra columns: the file must still cover every patient."""
    write_split(tmp_path, "train", *fake_patients(260, seed=1))
    test, tabs = fake_patients(40, seed=2, study=np.repeat([1, 2], 20), labels=False)
    tabs["PriorSUR"] = tabs["PriorSUR"].iloc[:0]
    tabs["ECG"] = tabs["ECG"].assign(QTCFTIME=np.nan)
    write_split(tmp_path, "test", test.assign(NEWCOLUMN=1), tabs, skip=("QS2",))
    test[[ID]].iloc[::-1].assign(prediction=0.0).to_csv(tmp_path / "sample_submission.csv", index=False)
    lines = []
    sub = pipeline.make_submission(tmp_path, tmp_path / "submission.csv", quick_members(), lines.append)
    assert not [x for x in lines if "WARNING" in x]
    assert list(sub[ID]) == list(test[ID].iloc[::-1]) and sub["prediction"].between(0, 1).all()
    by_id = sub.set_index(ID)["prediction"]
    assert by_id[test[ID][:20]].max() == 1.0 and by_id[test[ID][20:]].max() == 1.0              # ranked inside each study
    assert len(pd.read_csv(tmp_path / "submission.csv", dtype={ID: str})) == 40


def test_a_broken_member_is_reported_and_left_out():
    class Broken:
        def fit(self, X, t, e):
            raise RuntimeError("no such library")
    train, test = fake_patients(150, seed=1), fake_patients(10, seed=2, labels=False)
    lines, members = [], {"cat_compact": (Broken, "compact"), "pair_linear": (lambda: Ridge("pair", 1.0), "wide")}
    out = pipeline.fit_predict(*train, *test, members=members, log=lines.append)
    assert any("WARNING: cat_compact" in x for x in lines) and out["prediction"].nunique() > 1


def test_every_weight_belongs_to_a_member():
    assert all(set(w) <= set(pipeline.MEMBERS) and set(w) <= set(quick_members()) for w in pipeline.WEIGHTS.values())


def test_rank_score_is_symmetric():
    np.testing.assert_allclose(rank_score([3, 1, 2]), -rank_score([-3, -1, -2]))


def test_kaggle_notebook_is_up_to_date_and_stands_alone():
    text = build_notebook.TARGET.read_text(encoding="utf-8")
    assert text == build_notebook.build(), "run: python -m solvers.novartis.build_notebook"
    assert "from solvers" not in text and "import solvers" not in text
    space = {"__name__": "notebook"}
    exec(compile(text, "kaggle_notebook.py", "exec"), space)
    assert callable(space["make_submission"])
