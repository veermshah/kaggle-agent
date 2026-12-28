# Autoresearch (`main.py autoresearch`)

The rest of this agent chooses among built-in models and features. Autoresearch lets a Claude session write the model
itself: one file, `pipeline.py`, with one function, `fit_predict(data)`. The idea is Karpathy's
[autoresearch](https://github.com/karpathy/autoresearch): change one file, train for a fixed time, keep the change only
if the score improves, repeat. No code is taken from it.

```sh
python main.py autoresearch run -c SLUG --attempts 10                        # try it
python main.py autoresearch run -c SLUG --continuous --daily-cost 10         # nonstop until `autoresearch stop`
python main.py autoresearch run -c SLUG --objective blend --base-exp 452     # what does it add to our best ensemble?
python main.py autoresearch status -c SLUG
python main.py autoresearch approve -c SLUG --id 7                           # a person, after reading the code
```

## One attempt

1. A session gets the best `pipeline.py`, `notes.md`, the data profile and all results so far, and edits the first two.
   It cannot run anything.
2. The code goes through a static screen, then trains on every frozen fold in a child process of its own. If it crashes, the
   session gets the error and one chance to fix it.
3. It is kept if it beats the old version on all folds but at most one and by more than the standard error of the difference.
   As soon as it has lost too many folds for that, the rest is skipped. Otherwise the old version comes back.
   With `--objective blend` a version counts by what it adds to the ensemble. One that is clearly better alone and does the
   blend no harm is kept too: a weak model adds nothing, so small gains have to be able to add up first.
4. `notes.md` stays either way: failures teach as much as successes.

`workspaces/SLUG/autoresearch/program.md` is yours. The agent reads it before each attempt and cannot change it.

## What differs from the original

| | Karpathy | Here |
|---|---|---|
| Validation labels | in reach of the edited code | never given to it: the rows to predict are the fold's validation rows, the holdout and the test set, shuffled and unlabelled |
| Kept when | the score is lower | the gain beats the noise, fold by fold |
| Failed attempts | reset | reset, but their lessons stay in the notes |
| Who edits the program | the person | the person |

Choosing among many attempts on the same folds still favours lucky ones, only less. So trust a series of small gains
less than one large one, and look at the holdout (`promote`) before the final submission.

## Limits

The screen allows named functions of named libraries, and the child process has no secrets, no network, no processes and
no files outside its folder and the installed libraries. That is defence in depth, not a sandbox. An attempt only
produces a score. Its predictions join the experiments, and so the ensembles and submissions, after
`autoresearch approve`, which needs a person at a terminal.

Kaggle time is not simulated: a competition that wants a notebook needs the pipeline packaged by hand.
