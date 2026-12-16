Thanks to Melissa Data for an unusual problem: two months of data, no coordinates, and a test set where 80% of the score comes from ZIP codes you have never seen. This is a summary of what I did, what worked and, mostly, what didn't. Everything uses only `train.csv` and `test.csv`.

**Private 7.999 (43rd of 162), public 8.277.** Full code, the exact commands behind all 91 model runs and their saved predictions are on GitHub, with a longer paper-style write-up that has all the figures: [repository](https://github.com/blowmuffin/housing-affordability-kaggle) · [PAPER.md](https://github.com/blowmuffin/housing-affordability-kaggle/blob/main/PAPER.md).

## 1. Two problems in one metric

`score = 0.2 · RMSE(seen ZIPs) + 0.8 · RMSE(new ZIPs)`

- **Seen ZIPs (6,830).** June minus May is −0.33 on average, half the ZIPs don't move at all, and no feature correlates with the change (max |r| = 0.058). Carrying June forward is very hard to beat.
- **New ZIPs (1,704).** This is spatial interpolation without a map. They turned out to be a random 20% within each state, not clustered regions.

## 2. Validation that looks like the test

- **Folds over ZIP codes.** Each seen ZIP is one training row and folds are drawn over ZIPs, so a held-out fold is exactly "ZIPs the model has never seen".
- **July features → June label.** Feature definitions drift between months (senior share +9%, rent index computed differently in July). Training on the month the model is applied to was better in CV (12.49 vs 13.35) and on the LB (10.94 vs 11.35).
- **Label density.** A test ZIP can see 80% of ZIPs labelled; 5-fold CV only gives 64%. Moving to 10 folds (72%) lowered every model's error by 0.1–0.2.
- **Leakage.** Every label-based feature is computed out-of-fold, and nested out-of-fold for training rows. The attention net never sees its own ZIP's label.

## 3. Seen ZIPs: persistence + one drift

The July forecast is the June value, shifted on a logit scale (so ZIPs near 0 or 100 barely move): `logit(p') = logit(p) − 0.048`. The same shift is applied to the new-ZIP predictions, which are made at June level.

**To be upfront:** the −0.048 was set from the public scores of about six submissions that differed only in this number. It is one global scalar with no per-ZIP information. Private scores show the same ordering, and dropping it costs about 0.08 on private (8.131 vs 8.054).

## 4. Features: the ZIP number as a map

| Family | Labels? | What it is |
|---|---|---|
| base | no | 12 raw columns, ZIP as an integer, state, rent×12/income |
| rel | no | each column minus its ZIP3 mean and its metro mean (over all July rows, train + test) |
| rel2 | no | minus city / state / 10-nearest-ZIP-number means, plus ratios |
| lab | out-of-fold | label means of the 1–50 nearest labelled ZIP numbers; smoothed target encodings of ZIP3/ZIP2/metro/city/state |
| gwr | out-of-fold | local ridge regression on the 30/100 nearest labelled ZIPs |

The relative features were worth as much as the label features (LightGBM: 12.49 → 11.79 from `rel` alone). A free 0.14 came from fitting y/100 with a cross-entropy objective instead of squared error.

## 5. The model that made the difference: neighbour attention

For each ZIP, take the 32 nearest *labelled* ZIP numbers (never itself). Each neighbour becomes a token: both ZIPs' encodings, their difference, the neighbour's June label, log distance in ZIP numbers, and flags for same ZIP3/metro/city/state. A small MLP turns each token into an attention logit and a value; the weighted sum, joined with the query's own encoding, goes through a head and a sigmoid × 100.

Unlike a fixed k-NN average, it can ignore a close neighbour that looks different and trust a farther one that looks alike. What made it work:
- **Long training.** 60 epochs gave 10.95, 100 gave 10.67, and 150–250 with embeddings gave about 10.47.
- **Neighbour dropout.** Hiding 25% of tokens during training gave the best single net (10.45).

## 6. The blend: diversity beats strength

NNLS weights on out-of-fold predictions, fitted on all three fold splits stacked:

| Member | Single CV | Weight |
|---|---|---|
| TabPFN v2 (local, 8 estimators) | 10.66 | 0.27 |
| attention + label feats | 10.73 | 0.16 |
| attention | 10.66 | 0.13 |
| attention w64 + dropout | 10.45 | 0.12 |
| attention + embeddings | 10.58 | 0.11 |
| LightGBM (xent) | 11.56 | 0.11 |
| attention w128 | 10.49 | 0.09 |
| **blend** | **9.98** | |

The five attention nets have error correlations of 0.87–0.96 with each other. TabPFN and LightGBM sit at 0.73–0.86. I tried more than ten more attention-net variants; each matched the best single net and added almost nothing to the blend. TabPFN, which is unremarkable on its own, cut nested CV by 0.056 at once. Each member's test prediction averages 13 seeds.

![Error correlation between blend members](https://raw.githubusercontent.com/blowmuffin/housing-affordability-kaggle/main/paper/fig/fig08_error_correlation.png)

## 7. Journey

| Submission | Change | CV new | Public | Private |
|---|---|---|---|---|
| base0 | June persistence + LightGBM, July→June | 12.49 | 10.938 | 10.440 |
| blend1 | bounded objectives, rel/rel2, CatBoost + XGBoost | 11.17 | 9.568 | 8.951 |
| blend2 | + MLP | 10.71 | 8.906 | 8.478 |
| blend4 | averaging over 3 fold seeds | 10.43 | 8.746 | 8.385 |
| blend8 | + neighbour-attention nets | 10.11 | 8.352 | 8.143 |
| blend11_lgt | + July drift | 10.02 | 8.295 | 8.054 |
| **blend19_tb** | **+ TabPFN v2, 10 folds** | **9.99** | **8.277** | **7.999** |

Public and private correlate at 0.996 over all 28 subs, but only 0.72 among the best 19. With about 500 new ZIPs on public, close blends simply can't be told apart there.

![Submissions over time, public and private](https://raw.githubusercontent.com/blowmuffin/housing-affordability-kaggle/main/paper/fig/fig09_submissions.png)

## 8. What didn't work

- Stacking with LightGBM on member predictions (10.08 vs 10.02 for NNLS).
- Pairwise-difference trees (predict y_query − y_neighbour): same information as the attention net, worse model.
- A transformer layer across neighbour tokens (11.26), and multi-head attention (10.55 vs 10.47).
- Unlabelled neighbours as extra context tokens, and feature-space k-NN label means.
- CatBoost with native high-cardinality categoricals: 0 blend weight.
- Recalibrating the blend (linear, isotonic): slope 0.99, so it is already calibrated.

**Bug worth sharing.** With 10 folds, an MLP got *worse* with more data (10.72 → 10.95). A 10-fold training set has 6,147 rows, which is 24 batches of 256 plus **3**. Every epoch ended on a 3-row batch with a very noisy gradient, and Adam took a big step on it. Splitting each epoch into equal-sized batches fixed it (10.63). When a model gets worse with more data, check the training loop before the model.

## 9. Where the error is

On out-of-fold predictions (RMSE 9.92), the worst 10% of ZIPs carry 57% of the squared error. The smallest ZIPs by sample size are 60% harder than the largest (13.5 vs 8.4). There is **no** trend with distance to the nearest labelled ZIP number, which is why more neighbourhood context stopped paying off. States range from CA 6.7 to TX/CT about 12.5.

![Error by sample size, distance to nearest labelled ZIP and state](https://raw.githubusercontent.com/blowmuffin/housing-affordability-kaggle/main/paper/fig/fig12_error_anatomy.png)

From the competition files alone, I couldn't find a route much below this level. If you got well below that without outside data, I'd genuinely like to read how.

Thanks for reading, and congratulations to the winners.

*TabPFN v2 is used under the Prior Labs License (Apache-2.0 with attribution): built with TabPFN.*
