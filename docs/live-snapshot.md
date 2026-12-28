# Live snapshot: the contract between the agent and the public site

```
GPU machine: main.py publish ──POST /api/ingest (bearer token)──► Vercel site ──► Vercel Blob (live.json)
                                                                     ▲
                                              visitors: GET /api/live every ~10 s (CDN-cached)
```

`publishing/snapshot.py` builds one JSON document from SQLite + the workspaces; `publishing/publisher.py` posts it.
`site/` renders it. Neither side imports the other. This file is the contract; `"v"` changes if it breaks.

## What may be published (allow-list, never a deny-list)

Kaggle's rules forbid giving competition data to people who have not accepted the rules, and forbid sharing
competition code privately. The site is public, so the snapshot carries **progress and scores only**. Never
included: data rows or column names, feature definitions, hyperparameters, prediction files, feature code, raw
error text, file paths, PIDs, usernames, tokens. A hypothesis (`note`) is included **only after a competition's
deadline has passed**, and only if it passes a path/secret scrub. `text` and `plain` are generated from
templates, never copied from logs. The holdout score is never published (it is hidden from selection by design).

Competitions that are not trained here (an exact solver, or a private notebook) use the same shape: `task` may be null,
`best_cv` is the exact or local score or null, and their results appear as `"kind": "train"` with the model label "Solver" or
"Kaggle notebook". Their notes are never published, not even after the deadline.

## Shape (v1)

All times are ISO-8601 UTC. `null` means unknown. The site treats a snapshot older than 3 minutes as offline.

```jsonc
{
  "v": 1,
  "generated_at": "2026-12-23T19:00:00+00:00",
  "agent": {
    "state": "training",                       // training | thinking | idle
    "headline": "Training a CatBoost model on Predicting Employee Attrition",
    "since": "2026-12-23T18:40:00+00:00",      // when this state began (nullable)
    "totals": {"experiments": 101, "succeeded": 95, "compute_hours": 31.2, "submissions": 4, "competitions": 3}
  },
  "machine": {
    "gpu": {"name": "NVIDIA GeForce RTX 5070 Ti", "util_pct": 93, "mem_used_mb": 9120, "mem_total_mb": 16303,
            "temp_c": 61, "power_w": 240},     // null when there is no GPU
    "cpu_pct": 74, "ram_pct": 61,
    "history": [{"t": "2026-12-23T18:59:00+00:00", "gpu": 90, "cpu": 70}]   // oldest first, at most 90 points
    "others": [{                               // other computers, read over SSH (publish.machines); may be missing
      "name": "DGX Spark", "online": true,     // false: the last attempt failed or the reading is over 5 minutes old
      "read_at": "2026-12-23T18:59:30+00:00",  // when these figures were read, null when never
      "agent_busy": true,                      // one of the agent's own jobs is running there
      "gpu": {...}, "cpu_pct": 1, "ram_pct": 74, "history": [...]    // as above
    }]
  },
  "running": [{
    "id": 131, "competition": "playground-series-s6e12", "kind": "train",   // train | tune | ensemble
    "model": "catboost", "model_label": "CatBoost", "resource": "gpu",       // gpu | cpu
    "started_at": "2026-12-23T18:52:00+00:00", "folds_done": 2, "folds_total": 5, "eta_seconds": 340,
    "plain": "Training CatBoost on 5 different slices of the data to see how well it generalises."
  }],
  "competitions": [{
    "slug": "playground-series-s6e12", "title": "Predicting Employee Attrition",
    "url": "https://www.kaggle.com/competitions/playground-series-s6e12",
    "status": "live",                          // live (ranked, open) | practice (no end date) | finished
    "deadline": "2026-12-31T23:59:00+00:00",
    "format": "scored",                        // scored | judged (people grade it: no scores or rank); missing = scored
    "about": null,                             // one sentence on what it asks for, when `task` cannot say it
    "task": "binary",                          // binary | multiclass | regression, or null for any other kind of task
    "metric": {"name": "roc_auc", "label": "ROC AUC", "direction": "maximize",
               "explain": "How often the model ranks a true case above a false one. 0.5 is guessing, 1.0 is perfect."},
    "best_cv": 0.84012, "best_public": 0.84170, "best_private": null,
    "rank": 210, "teams": 2671, "leader_score": 0.84540,       // all nullable
    "experiments": 42, "submissions": 3,
    "progress": [{"t": "2026-12-23T18:20:00+00:00", "score": 0.8371, "id": 101, "model_label": "LightGBM"}],
                                               // only experiments that set a new best CV, oldest first
    "models": [{"model": "lgbm", "label": "LightGBM", "best_cv": 0.8371, "runs": 12}]   // best first
  }],
  "experiments": [{                            // newest first, at most 200
    "id": 130, "competition": "playground-series-s6e12", "kind": "train", "model": "lgbm",
    "model_label": "LightGBM", "status": "succeeded",   // queued | running | succeeded | failed | timeout
    "cv": 0.8371, "new_best": true, "seconds": 210.4, "resource": "cpu",
    "created_at": "...", "finished_at": "...",
    "plain": "Trained LightGBM with 2 extra feature sets.", "note": null
  }],
  "submissions": [{                            // newest first
    "id": 4, "competition": "playground-series-s6e12", "submitted_at": "...", "cv": 0.8401,
    "public": 0.8417, "private": null, "status": "scored",     // submitted | scored | error
    "model_label": "Ensemble", "by": "agent"   // agent | human
  }],
  "activity": [{                               // newest first, at most 60
    "t": "...", "type": "new_best",            // started | finished | new_best | submitted | scored | failed | joined | paused
    "competition": "playground-series-s6e12", "text": "New best score: 0.8401 with an ensemble."
  }]
}
```

`POST /api/ingest`: `Authorization: Bearer <token>`, `Content-Type: application/json`, body at most 1 MB.
Returns `{"ok": true}`; 401 bad token, 413 too large, 422 wrong shape.
`GET /api/live`: the latest snapshot, or 404 `{"error": "no snapshot yet"}`.
