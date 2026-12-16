# Predicting Housing Affordability in the U.S. — solution code (Ayush Kasare)

Kaggle community competition by Melissa Data Science. Final private leaderboard: **rank 43 / 162, score 7.999**
(public 8.277). Winning submission: `subs/blend19_tb.csv`
(sha256 `26994c814b4ffac7de4e6050fddca43e67ccaaa786c17de31562bf6cd7dde7ce`).

| Document | Content |
|---|---|
| [PAPER.md](PAPER.md) | full write-up in paper form, with figures and tables (renders on GitHub; [paper/index.html](paper/index.html) is the interactive version) |
| [kaggle_writeup.md](kaggle_writeup.md) | shorter solution write-up as posted on Kaggle ([published here](https://www.kaggle.com/competitions/predicting-housing-affordability-in-the-u-s/writeups/43rd-place-persistence-for-seen-zips-attention)); cover and card images in `paper/kaggle/` |
| [METHODOLOGY.md](METHODOLOGY.md) | modelling approach, feature engineering, validation, compliance statement |
| [ENVIRONMENT.md](ENVIRONMENT.md) | hardware, operating system, library versions, run times |
| [EXPERIMENTS.md](EXPERIMENTS.md) | working log: every CV run, every submission, dead ends |
| [repro/jobs_blend19_tb.txt](repro/jobs_blend19_tb.txt) | the 91 training/inference commands behind the final submission |
| [repro/blend19_tb.sh](repro/blend19_tb.sh) | blends the 91 runs and writes the submission file |

## Layout

```
src/common.py   data loading, zip-level folds, RMSE
src/feats.py    feature engineering (label-free families base/rel/rel2; label families lab/gwr, out-of-fold)
src/cv.py       tabular models for new ZIPs: LightGBM / XGBoost / CatBoost / MLP / TabPFN  (training + inference)
src/nbr.py      neighbour-attention network                                               (training + inference)
src/blend.py    non-negative least-squares blend + seen-ZIP persistence + July drift -> subs/NAME.csv
src/kjob.py     packs job lines into a private Kaggle GPU script kernel and fetches its outputs
oof/            saved out-of-fold and test predictions of the 91 final runs (*.npy) + oof/scores.tsv (run log)
subs/           blend19_tb.csv (final, best private) and blend11_lgt_tb.csv (second auto-selected submission)
data/           NOT in the repository (competition rule: data may not be redistributed) — see step 1
```

Training and inference are one step per model: every `cv.py` / `nbr.py` run fits the model and writes its
predictions (`oof/NAME_oof.npy` for the 6,830 training ZIPs out-of-fold, `oof/NAME_test.npy` for the 1,704 new ZIPs).
No model weights are stored; the blend works on these prediction files.

## Reproduction

### 1. Data
Download the three competition files from the Kaggle competition page and place them in `data/`:
`data/train.csv`, `data/test.csv`, `data/sample_submission.csv`. No other data is read anywhere in the code.

### 2. Environment
Python 3.13 and `pip install -r requirements.txt` (see [ENVIRONMENT.md](ENVIRONMENT.md)). TabPFN downloads its public
**v2** weights from Hugging Face on first use (ungated, no account or token needed).

### 3a. Quick check — rebuild the submission from the saved predictions (seconds, CPU)
```
bash repro/blend19_tb.sh check19          # writes subs/check19.csv
cmp subs/check19.csv subs/blend19_tb.csv  # byte-identical (verified 2026-12-15 on the author's machine)
```
Expected console output ends with `blend new-zip CV 9.9767 (nested-weights 9.9862) per split`.

### 3b. Full retrain — regenerate every prediction file (about 9 GPU-hours on one Tesla T4 + 15 min CPU)
Run all 91 lines of `repro/jobs_blend19_tb.txt` from `src/`, e.g. in Git Bash / Linux:
```
cd src
grep -v '^#' ../repro/jobs_blend19_tb.txt | while read -r line; do eval "python -W ignore $line"; done
cd .. && bash repro/blend19_tb.sh
```
or, as it was done originally, on Kaggle's free GPU (the script kernel is private and attaches only the competition data):
```
cd src
python kjob.py make hp-final ../repro/jobs_blend19_tb.txt tabpfn==9.2.0
python -m kaggle kernels push -p ../kaggle_jobs/hp-final --accelerator NvidiaTeslaT4
python kjob.py fetch hp-final            # after the kernel status is COMPLETE
cd .. && bash repro/blend19_tb.sh
```
(Kaggle limits a session to 12 h; originally the jobs were split over several kernels.)

**What to expect from a full retrain.** Seeds are fixed for folds, model initialisation and batch order, but GPU
training (cuDNN / CUDA kernels) and different library builds are not bit-reproducible, and LightGBM depends slightly on
thread count. A retrain therefore gives the same submission up to seed-level noise, not the same bytes: per-run CV
scores should match `oof/scores.tsv` to about ±0.05 RMSE, and because the final prediction averages 13 runs per member
the blended new-ZIP predictions should differ from `subs/blend19_tb.csv` by roughly 0.2–0.4 points per ZIP (std), which
moves the leaderboard score by about ±0.01–0.02. Step 3a is exact.

## Results

| | new-ZIP CV RMSE (nested blend weights) | public | private |
|---|---|---|---|
| `blend19_tb` (final) | 9.986 | 8.277 | **7.999** |
| `blend11_lgt_tb` (second selected) | 10.047 | 8.283 | 8.055 |

Score = 0.2·RMSE(seen ZIPs) + 0.8·RMSE(new ZIPs), lower is better.
