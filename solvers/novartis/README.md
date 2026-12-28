# Novartis - Breast Cancer Progression Prediction

Ranks patients by progression risk from their first 99 days. The score is the mean of Harrell's C inside the trial
(`STUDYTYPE` 1) and inside the registry (`STUDYTYPE` 2). Only registry patients have labels.

| File | What it does |
|---|---|
| `features.py` | one row per patient from all nine tables |
| `models.py` | C-index, ridge Cox, pair and Student-t AFT rankers (linear or degree-2 kernel), boosted Cox/AFT, forests, yearly horizons |
| `pipeline.py` | the blend and the submission |
| `evaluate.py` | repeated event-stratified folds, paired comparisons, trial stress test |
| `kaggle_notebook.py` | generated: everything needed on Kaggle in one file |

```sh
python -m solvers.novartis.evaluate --data DATA_DIR --repeats 5     # DATA_DIR holds train.csv and test.csv
python -m solvers.novartis.pipeline --data DATA_DIR --out submission.csv
python -m solvers.novartis.build_notebook                           # after editing features, models or pipeline
```

On Kaggle: paste `kaggle_notebook.py` into one cell of a CPU notebook with internet off and only the competition data
attached. It finds the data by itself and takes well under a minute.

## Limits to keep in mind

- Masked columns stay numbered codes. The hosts said not to work out their meaning (rule C.13.c), so no single masked
  code gets a name, a hand-made interaction or a fixed direction. Several public notebooks do not hold to this.
- No external data and no pretrained model is used. TabPFN v2 was tried and did not add a measurable gain.
- The stress test imitates how a trial might record patients differently. It does not measure trial performance.
- Local folds see the registry half of the score only. On them the blend reaches C 0.658 to 0.659 (5 x 5 folds), 0.004 to
  0.005 above the first version. The standard error of that gain over resampled patients is about 0.002.
- The standard error of the score is about 0.023 on the public split and 0.017 on the private one, so a single
  leaderboard step of 0.01 says little. Compare models with `evaluate.compare`, on the same patients.

## Tried on 27 December 2026, no gain beyond noise

Change in C against the current blend, 5 x 5 registry folds, with the standard error over resampled patients:

| Idea | Change | SE |
|---|---|---|
| "seen in 3 or more visit tables on days 77 to 99" in the three linear members | +0.0013, +0.0011 on other folds | 0.0010 |
| a ridge Cox pulled towards the signs in `ClinicalScore` as one more vote | +0.0009, +0.0006 on other folds | 0.0008 |
| both together | +0.0021, +0.0017 on other folds | 0.0012 |
| restricted mean survival time from pseudo-observations, three versions, as one more vote | -0.0002 to +0.0002 | 0.0006 to 0.0008 |
| clinical score with two votes instead of one in the trial blend | -0.0003, -0.0010 on other folds | 0.0013 |

Both sets of folds use the same patients, so the second number is not independent evidence.

The number of patients is what limits the score. Trained on 115, 230, 460, 690 and 917 patients the blend reaches
0.614, 0.637, 0.647, 0.653 and 0.660 (standard error about 0.004 each).
