"""Patient-level features for the Novartis breast cancer competition (slug novartis-breastcancer).

Rules this file keeps on purpose:
* Masked columns (METALOC, RECSTATUS, AEACNRIB, PTMEDNAM, MedDRA/ATC codes) are used only as numbered codes. The hosts
  asked entrants not to work out what they mean, so no code is singled out by name or given a hand-set direction.
* QRSINTERV and PRINTERV are never read: they do not exist for trial patients (STUDYTYPE 1).
* How often something was recorded (visit counts, event totals) goes into the separate groups "schedule" and
  "intensity", because a trial protocol records far more than routine care does. Models leave them out by default.

The recency transform 1 / (1 + days / tau) and the fused heart rate follow ideas in public notebooks by prvsiyan and
caoyupeng (both Apache 2.0); the code here is our own.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ID, TIME, EVENT, STUDY = "USUBJID", "PROGRESSDAY", "PROGRESS", "STUDYTYPE"
TABLES = {
    "VS": ("VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"]),
    "ECOG": ("ECOGDAY", ["ECOG"]),
    "ECG": ("ECGDAY", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]),
    "QS1": ("QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
    "QS2": ("QSDAY", ["SCORE4", "SCORE5"]),
    "PriorMED": ("PTMEDSTARTDAY", ["PTMEDNAM", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]),
    "PriorRAD": ("RADIOSTARTDAY", ["RADIOENDDAY", "RADIOSET", "RADIOLOC"]),
    "PriorSUR": ("SURGERYDAY", ["SURGERYRESIDIS"]),
}
LANDMARK = 99                    # features stop here by the competition's design
SKIP_GROUPS = ("schedule", "intensity", "clock")

# A short list for the models that do better with few columns. Every code of a masked family is in, or none.
COMPACT = ["age", "postmeno", "denovo", "dx_log", "meta", "locally_adv", *(f"site{k}" for k in range(1, 7)), "n_sites",
           *(f"receptor{k}" for k in range(1, 4)), "grade", "therapy1", "therapy3", "med_n", "med_progressed", "med_pd",
           "ecog_base", "ecog_last", "ecog_max", "clock_end", "clock_start", "clock_first", "clock_rad", "clock_sur",
           "clock_relapse", "clock_progressed", "clock_adjuvant", "med_within_1y", "med_within_6m", "progressed_1y",
           "med_other_setting", "pretreated"]
# For the linear models: how long the disease stayed away, with steps at the usual 2 and 5 years. Trees find such cuts.
INTERVAL = ["relapse_years", "relapse_2y", "relapse_5y"]
MEASURED = ["pulsep_mean", "sbp_mean", "hr_mean", "bmi_mean", "weight_pct", "qtc_mean", "qol_global_mean",
            "qol_function_mean", "qol_symptoms_mean", "br_symptoms_mean", "br_function_mean", "ecog_mean"]


def find_data_root(hint=None) -> Path:
    """The folder holding train.csv and test.csv, wherever Kaggle mounted it."""
    places = [hint, os.environ.get("NOVARTIS_DATA"), "/kaggle/input/novartis-breastcancer",
              "/kaggle/input/competitions/novartis-breastcancer"]
    for place in filter(None, places):
        if (Path(place) / "train.csv").exists() and (Path(place) / "test.csv").exists():
            return Path(place)
    base = Path("/kaggle/input")
    for found in sorted(base.rglob("train.csv")) if base.exists() else []:
        if (found.parent / "test.csv").exists() and (found.parent / "train" / "ECOG.csv").exists():
            return found.parent
    raise FileNotFoundError("no folder with train.csv, test.csv and train/ECOG.csv; pass --data or set NOVARTIS_DATA")


def load_split(root, split: str):
    """(patient table, {table name: long table}). A missing or empty table becomes an empty frame with its columns."""
    root = Path(root)
    base = pd.read_csv(root / f"{split}.csv", dtype={ID: str})
    tables = {}
    for name, (day, cols) in TABLES.items():
        path = root / split / f"{name}.csv"
        try:
            t = pd.read_csv(path, dtype={ID: str})
        except (FileNotFoundError, pd.errors.EmptyDataError):
            t = pd.DataFrame({ID: pd.Series(dtype=str)})
        t = t.reindex(columns=[ID, day, *cols])
        for c in [day, *cols]:
            t[c] = pd.to_numeric(t[c], errors="coerce").astype(float)
        tables[name] = t
    return base, tables


def recency(days_ago, tau: float):
    """1 for something that just happened, fading to 0 with age; 0 when it never happened."""
    d = np.asarray(days_ago, float)
    return np.where(np.isnan(d), 0.0, 1.0 / (1.0 + np.clip(np.nan_to_num(d), 0, None) / tau))


def _visits(t: pd.DataFrame, day: str, col: str, ids, prefix: str) -> pd.DataFrame:
    """Level and change of one measurement: baseline, last, mean, and last minus baseline once 28 days have passed."""
    x = t[[ID, day, col]].dropna()
    x = x[x[day] <= LANDMARK].groupby([ID, day], as_index=False)[col].median().sort_values([ID, day])
    g = x.groupby(ID)
    early = x[x[day] <= 14].assign(gap=lambda z: z[day].abs()).sort_values([ID, "gap"], kind="stable")
    base = early.groupby(ID)[col].first()
    late = x[x[day] >= 28].groupby(ID)[col].last()
    out = pd.DataFrame({f"{prefix}_base": base, f"{prefix}_last": g[col].last(), f"{prefix}_mean": g[col].mean()})
    out[f"{prefix}_chg"] = late - base
    return out.reindex(ids)


def _count(mask: pd.Series, who: pd.Series, ids) -> np.ndarray:
    return mask.astype(float).groupby(who).sum().reindex(ids).fillna(0.0).to_numpy()


def _ago(t: pd.DataFrame, col: str, ids, mask=None) -> np.ndarray:
    """Days from the latest record to day 0 (negative days are before treatment); NaN if there is none."""
    t = t if mask is None else t[mask]
    return -t.groupby(ID)[col].max().reindex(ids).to_numpy(float)


def build_features(base: pd.DataFrame, tables: dict) -> tuple[pd.DataFrame, dict]:
    """One row per patient in the order of ``base``, and {feature: group}."""
    ids = pd.Index(base[ID])
    b = base.set_index(ID).apply(pd.to_numeric, errors="coerce")
    b = b.reindex(columns=b.columns.union(NEEDED, sort=False)).astype(float)
    cols, groups = {}, {}

    def add(group, **new):
        for k, v in new.items():
            cols[k], groups[k] = np.asarray(v, float), group

    # --- who the patient is and what the disease looked like at the start
    dx = -b["STAGEINITDAY"].to_numpy()
    stage, denovo = b["STAGEINIT"], (b["STAGEINIT"] == 8).astype(float).where(b["STAGEINIT"].notna())
    grade = b["HISTGRAD"].where(b["HISTGRAD"] != 99).clip(upper=3)
    add("patient", age=b["AGEGROUP"], young=(b["AGEGROUP"] <= 2), old=(b["AGEGROUP"] >= 4), postmeno=b["MENOSTAT"])
    add("disease", stage_init=stage, denovo=denovo, grade=grade, dx_log=np.log1p(np.clip(dx, 0, None)),
        relapse_recency=np.where(stage < 8, recency(dx, 1095), 0.0), meta=b["META"], locally_adv=b["LOC"])
    years = dx / 365.25                          # 0 for a patient whose disease had already spread at diagnosis
    add("disease", relapse_years=np.where(stage == 8, 0.0, np.minimum(years, 20)),
        relapse_2y=(stage < 8) & (years < 2), relapse_5y=(stage < 8) & (years < 5))
    site = b[[f"METALOC{k}" for k in range(1, 7)]]
    add("sites", **{f"site{k}": b[f"METALOC{k}"] for k in range(1, 7)}, n_sites=site.sum(axis=1, min_count=1))
    add("receptors", **{f"receptor{k}": b[f"RECSTATUS{k}"] for k in range(1, 4)})
    add("therapy", **{f"therapy{k}": b[f"THERAPY{k}"] for k in range(1, 4)})
    add("safety", dose_action1=(b["AEACNRIB"] == 1), dose_action2=(b["AEACNRIB"] == 2), any_sae=(b["SAECOUNT"] > 0),
        any_ctc3=(b["CTCCOUNT"] > 0))
    add("intensity", **{f"log_{c.lower()}": np.log1p(b[c]) for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT")})

    # --- the first 99 days
    vs, ecg, qs1, qs2 = (tables[k].copy() for k in ("VS", "ECG", "QS1", "QS2"))
    vs["BMI"] = vs["WEIGHT"] / (vs[ID].map(vs.groupby(ID)["HEIGHT"].median()) / 100) ** 2
    vs["PULSEP"] = vs["SYSBP"] - vs["DIABP"]
    rr = ecg["RRINTERV"].fillna(60000 / ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"] > 0)).clip(300, 1800)
    ecg["QTC"] = ecg["QTCFTIME"].fillna(ecg["QTINTERV"] / np.cbrt(rr / 1000)).clip(330, 560)
    heart = pd.concat([vs[[ID, "VSTESTDAY", "HRTRATE"]].set_axis([ID, "DAY", "HR"], axis=1),
                       ecg[[ID, "ECGDAY", "EGHEARTRAT"]].set_axis([ID, "DAY", "HR"], axis=1)])
    for group, t, day, col, name in (
            ("ecog", tables["ECOG"], "ECOGDAY", "ECOG", "ecog"), ("vitals", heart, "DAY", "HR", "hr"),
            ("vitals", vs, "VSTESTDAY", "SYSBP", "sbp"), ("vitals", vs, "VSTESTDAY", "PULSEP", "pulsep"),
            ("vitals", vs, "VSTESTDAY", "BMI", "bmi"), ("vitals", vs, "VSTESTDAY", "WEIGHT", "weight"),
            ("ecg", ecg, "ECGDAY", "QTC", "qtc"), ("qol", qs1, "QSDAY", "SCORE1", "qol_global"),
            ("qol", qs1, "QSDAY", "SCORE2", "qol_function"), ("qol", qs1, "QSDAY", "SCORE3", "qol_symptoms"),
            ("qol", qs2, "QSDAY", "SCORE4", "br_symptoms"), ("qol", qs2, "QSDAY", "SCORE5", "br_function")):
        add(group, **_visits(t, day, col, ids, name))
    ecog = tables["ECOG"]
    worst = ecog[ecog["ECOGDAY"] <= LANDMARK].groupby(ID)["ECOG"].max().reindex(ids).to_numpy(float)
    add("ecog", ecog_max=worst)
    add("vitals", weight_pct=100 * cols["weight_chg"] / cols["weight_base"], shock_index=cols["hr_mean"] / cols["sbp_mean"])
    good, bad = (pd.DataFrame({k: cols[k] for k in names}).mean(axis=1) for names in (
        ("qol_global_mean", "qol_function_mean", "br_function_mean"), ("qol_symptoms_mean", "br_symptoms_mean")))
    add("qol", wellbeing=good - bad)
    for name in ("VS", "ECOG", "ECG", "QS1"):
        t, day = tables[name], TABLES[name][0]
        add("schedule", **{f"{name.lower()}_days": t.groupby(ID)[day].nunique().reindex(ids).fillna(0),
                           f"{name.lower()}_lastday": t.groupby(ID)[day].max().reindex(ids)})

    # --- treatment before this study
    med, rad, sur = tables["PriorMED"], tables["PriorRAD"], tables["PriorSUR"]
    end = med.assign(PTMEDENDDAY=med["PTMEDENDDAY"].fillna(med["PTMEDSTARTDAY"]))
    start_ago, end_ago = _ago(med, "PTMEDSTARTDAY", ids), _ago(end, "PTMEDENDDAY", ids)
    first_ago = -med.groupby(ID)["PTMEDSTARTDAY"].min().reindex(ids).to_numpy(float)
    length = (end["PTMEDENDDAY"] - end["PTMEDSTARTDAY"]).clip(lower=0).groupby(med[ID]).sum().reindex(ids).fillna(0)
    n_med = _count(med["PTMEDNAM"].notna(), med[ID], ids)
    add("prior_med", med_n=n_med, med_any=n_med > 0, med_start_rec1=recency(start_ago, 365),
        med_start_rec2=recency(start_ago, 730), med_start_rec5=recency(start_ago, 1825),
        med_end_rec1=recency(end_ago, 365), med_end_rec3=recency(end_ago, 1095),
        med_log_start=np.log1p(np.clip(start_ago, 0, None)), med_log_end=np.log1p(np.clip(end_ago, 0, None)),
        med_log_length=np.log1p(length), med_end_over_dx=end_ago / np.clip(dx, 30, None),
        med_progressed=_count(med["PTMEDREAS"] == 1, med[ID], ids), med_pd=_count(med["PTMEDBRESP"] == 4, med[ID], ids))
    for k in range(1, 6):
        add("prior_med", **{f"med_class{k}": recency(_ago(med, "PTMEDSTARTDAY", ids, med["PTMEDNAM"] == k), 730)})
    for k in range(1, 4):
        add("prior_med", **{f"med_set{k}": recency(_ago(med, "PTMEDSTARTDAY", ids, med["PTMEDSET"] == k), 730)})
        add("prior_local", **{f"rad_set{k}": recency(_ago(rad, "RADIOSTARTDAY", ids, rad["RADIOSET"] == k), 730)})
    rad_ago, sur_ago = _ago(rad, "RADIOSTARTDAY", ids), _ago(sur, "SURGERYDAY", ids)
    n_rad, n_sur = rad.groupby(ID).size().reindex(ids).fillna(0), sur.groupby(ID).size().reindex(ids).fillna(0)
    add("prior_local", rad_n=n_rad, rad_rec=recency(rad_ago, 730), rad_log=np.log1p(np.clip(rad_ago, 0, None)),
        sur_n=n_sur, sur_rec=recency(sur_ago, 730), sur_log=np.log1p(np.clip(sur_ago, 0, None)),
        sur_residual=_count(sur["SURGERYRESIDIS"] == 1, sur[ID], ids))
    longest = pd.DataFrame({"a": dx, "b": first_ago, "c": rad_ago, "d": sur_ago}).max(axis=1)
    add("prior_med", history_log=np.log1p(longest.clip(lower=0)),
        latest_rec=np.max([cols["med_start_rec2"], cols["rad_rec"], cols["sur_rec"], cols["relapse_recency"]], axis=0),
        fulvestrant_after_med=np.asarray(cols["therapy1"]) * cols["med_end_rec1"])

    # --- the same history once more as a sharper clock, exp(-years), and as plain yes/no flags. Trees use these well.
    # Idea from goodpjw2008's public notebook (Apache 2.0). A course without an end date counts as still running.
    who, last_day = med[ID], med["PTMEDENDDAY"]
    running = last_day.isna() & med["PTMEDSTARTDAY"].notna()

    def clock(days):
        return np.exp(-np.clip(np.where(np.isnan(days), np.inf, days), 0, None) / 365.25)

    def flag(mask):
        return _count(mask, who, ids) > 0
    add("clock", clock_end=clock(end_ago), clock_start=clock(start_ago), clock_first=clock(first_ago),
        clock_rad=clock(_ago(rad, "RADIOENDDAY", ids)), clock_sur=clock(sur_ago),
        clock_relapse=np.where(stage == 8, 0.0, clock(dx)),
        clock_progressed=clock(_ago(med, "PTMEDENDDAY", ids, med["PTMEDREAS"] == 1)),
        clock_adjuvant=clock(_ago(med, "PTMEDENDDAY", ids, med["PTMEDSET"] == 1)),
        **{f"clock_class{k}": clock(_ago(med, "PTMEDENDDAY", ids, med["PTMEDNAM"] == k)) for k in range(1, 6)})
    add("clock", med_within_1y=flag((last_day > -365) | running), med_within_6m=flag((last_day > -183) | running),
        progressed_1y=flag((med["PTMEDREAS"] == 1) & (last_day > -365)), med_other_setting=flag(med["PTMEDSET"] == 3))
    add("clock", pretreated=np.maximum(cols["progressed_1y"], cols["med_other_setting"]))
    return pd.DataFrame(cols, index=ids), groups


NEEDED = ["STAGEINITDAY", "STAGEINIT", "HISTGRAD", "AGEGROUP", "MENOSTAT", "META", "LOC", "AEACNRIB", "SAECOUNT",
          "CTCCOUNT", "MHCOUNT", "CMCOUNT", *(f"METALOC{k}" for k in range(1, 7)),
          *(f"RECSTATUS{k}" for k in range(1, 4)), *(f"THERAPY{k}" for k in range(1, 6))]


def model_columns(X: pd.DataFrame, groups: dict, skip=SKIP_GROUPS, min_minor: int = 10) -> list:
    """Columns a model may use: not in a skipped group, and at least ``min_minor`` patients off the most common value."""
    keep = []
    for c in X:
        if groups[c] in skip:
            continue
        counts = X[c].value_counts(dropna=False)
        if len(counts) > 1 and len(X) - counts.iloc[0] >= min_minor and X[c].nunique() > 1:
            keep.append(c)
    return keep
