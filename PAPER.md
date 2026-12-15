# Persistence for the known, attention for the unknown

### Predicting ZIP-level housing affordability from two months of data

**Ayush Kasare** · Independent · Kaggle community competition *Predicting Housing Affordability in the U.S.* (Melissa Data Science) · December 2026

Code: https://github.com/blowmuffin/housing-affordability-kaggle · Version with interactive figures: [paper/index.html](paper/index.html) (open in a browser)

---

> **Abstract.** We predict the percentage of households that can afford housing in each U.S. ZIP code for July 2026, given only May and June for 6,830 ZIP codes and nothing at all for 1,704 held-out ones. The two halves of the task behave differently. For ZIP codes already seen, the month-to-month change is almost pure noise, so the best forecast is last month's value moved by one global drift. For unseen ZIP codes the problem is spatial interpolation without coordinates: we treat the ZIP number as a one-dimensional map and build a neighbour-attention network that learns how much each nearby ZIP code's label should transfer. An ensemble of five such networks, a pretrained tabular foundation model (TabPFN v2) and a gradient-boosted tree model reduces cross-validated error on unseen ZIP codes from 12.49 to 9.99 percentage points. The final submission scored **7.999** on the private leaderboard (rank 43 of 162) using no data beyond the competition files.
>
> *Index terms* — spatial interpolation, tabular deep learning, attention, ensemble learning, cross-validation design, foundation models.

| Private score | Private rank | New-ZIP CV RMSE, first model → final blend | Model runs in the final file |
|---:|---:|---:|---:|
| **7.999** | **43 / 162** | **12.49 → 9.99** | **91** |

![Fig. 1](paper/fig/fig01_pipeline.svg)

***Fig. 1.** The whole method. Seen ZIP codes are forecast by persistence plus one global drift; new ZIP codes by a weighted blend of seven models trained on July features of the seen ZIP codes against their June labels. Bar lengths in the model box are the blend weights.*

**Contents:** [I. Introduction](#i-introduction) · [II. Data](#ii-data-and-what-it-says-before-any-model) · [III. Validation](#iii-validation-that-imitates-the-test) · [IV. Seen ZIPs](#iv-seen-zip-codes-persistence-and-one-drift) · [V. Features](#v-features-the-zip-number-as-a-map) · [VI. Models](#vi-models) · [VII. Ensemble](#vii-ensemble-diversity-beats-strength) · [VIII. Results](#viii-results) · [IX. Error analysis](#ix-where-the-remaining-error-lives) · [X. What failed](#x-what-did-not-work-and-one-bug-that-taught-something) · [XI. Discussion](#xi-discussion-and-limitations) · [XII. Conclusion](#xii-conclusion) · [References](#references)

---

## I. Introduction

*One metric, two problems: a forecasting problem that is almost solved by doing nothing, and an interpolation problem that carries 80% of the score.*

The competition asks for `AffordabilityPercentageTrue` — the share of households in a ZIP code that can afford housing, an integer from 0 to 100 — for July 2026. Training data cover May and June for 6,830 ZIP codes. The test set contains July rows for those same ZIP codes plus 1,704 ZIP codes that never appear in training. The score is

```
score = 0.2 · RMSE(seen ZIPs, July) + 0.8 · RMSE(new ZIPs, July)        lower is better
```

Two rules shaped everything. First, no external data of any kind: no ZIP coordinates, no Census or housing-market tables, no lookups. That removes the obvious way to locate a ZIP code. Second, the public leaderboard is computed on 30% of the test rows, roughly 500 new ZIP codes, which makes it too noisy to choose between close models. Every decision in this paper is therefore made by cross-validation, and the leaderboard is used as a sanity check — with one disclosed exception (Section IV).

**Contributions.** (1) A validation design that mirrors the test situation, including the density of labelled neighbours. (2) A neighbour-attention network that uses the ZIP number as a one-dimensional geography and learns how much each neighbour's label should transfer. (3) Evidence that a pretrained tabular foundation model adds a genuinely different inductive bias to such an ensemble. (4) A record of the negative results, which outnumber the positive ones.

## II. Data, and what it says before any model

*The target is wide and bimodal; the month-to-month change is a coin flip around zero.*

Each row has twelve numeric columns (sample size, a rent index, median household income, owner and renter shares, length of residence, household size and composition, shares of young and senior adults) plus state, city and metro names. Table I summarises the shape of the problem.

**Table I.** Dataset at a glance

| Item | Value |
|---|---:|
| Seen ZIP codes (train: May, June; test: July) | 6,830 |
| New ZIP codes (test only, a stratified 20% per state) | 1,704 |
| Target mean / median / standard deviation (June) | 44.5 / 46 / 28.4 |
| June − May change: mean / median / standard deviation | −0.33 / 0 / 1.21 |
| Share of ZIP codes whose income changed between months | 0% |
| Largest \|correlation\| between change in target and change in any feature | 0.058 |

![Fig. 2](paper/fig/fig02_target_change.png)

***Fig. 2.** (a) June target, ZIP codes per 5-point bin: a spike of near-zero ZIP codes (659 below 5%) sits beside a broad hump around 50–80%, so a model has to handle both regimes. (b) June minus May per ZIP code (ends include everything beyond ±6): half the ZIP codes do not move at all and 87% move by at most one point. With no feature able to predict the change, the right forecast for a seen ZIP code is its last value.*

![Fig. 3](paper/fig/fig03_correlations.png)

***Fig. 3.** Pearson correlation of each feature with the June target. Household composition (children, household size) predicts affordability better than rent or income alone — the ratio of rent to income is only −0.28. No single feature explains much, which is why the gain had to come from context: where a ZIP code sits and what its neighbours look like.*

## III. Validation that imitates the test

*Hold out ZIP codes, not rows; train on July features; and match how many labelled neighbours a new ZIP code will have.*

**Grouped folds.** Each seen ZIP code is one training row (July features → June label) and folds are drawn over ZIP codes, so a held-out fold is a set of ZIP codes the model has never seen — exactly the situation of the 1,704 new ones. The new ZIP codes turned out to be a random 20% within each state rather than clustered regions (probability that the next ZIP number is also new: 0.22 against a base rate of 0.20), so random folds are a fair imitation.

**July features, June labels.** Feature definitions drift between months (the senior share rises 9%, household size 2%, the rent index is computed differently in July). Training on the month the model will be applied to was better both in cross-validation (12.49 vs 13.35 RMSE) and on the leaderboard (10.938 vs 11.346). The model therefore predicts June-level affordability from July descriptions; Section IV moves it to July.

**Label density.** Many features and the attention network look at labelled neighbours. In five-fold CV only 64% of ZIP codes are labelled while a test ZIP code sees 80%. The final models use ten folds (72%), which lowered every model's error by 0.1–0.2 and changed the blend weights very little.

![Fig. 4](paper/fig/fig04_density.png)

***Fig. 4.** Share of ZIP codes whose label a held-out ZIP code can see. Ten-fold CV narrows the gap to the test situation; the remaining 8 points make CV slightly pessimistic, which is the safe direction.*

> **Leakage control.** A ZIP code's own label never enters its own features. Label features for held-out rows are computed from the training fold only; for training rows they are computed out-of-fold inside the training fold (5 or 10 inner folds), so both see features of the same quality. The attention network excludes the query ZIP code from its own neighbour list. Aggregates that use July *features* of all ZIP codes, train and test, are label-free and therefore allowed.

## IV. Seen ZIP codes: persistence and one drift

*Nothing beat last month's value. What remained was the level shift from June to July.*

Within the training data, carrying May forward to June gives an RMSE of 1.252; subtracting the average change (−0.33) gives 1.208; no model of the change did better, because the change is unrelated to the features (Fig. 2b). A seen ZIP code's July forecast is therefore its June value, shifted on the logit scale so that ZIP codes near 0 or 100 move less:

```
p = (y/100 + 0.005) / (1.005 − y/100)      logit(p′) = logit(p) + δ      δ = −0.048
```

The same δ is applied to the new-ZIP predictions, which are made at June level.

**Disclosure.** δ was not estimated from the training data. The May→June shift is −0.019 on this scale, but June→July is larger, and we set δ from the public scores of six submissions that differed only in this level (Fig. 5). It is one number for all ZIP codes and carries no per-ZIP information, but it is leaderboard feedback, and we state it so the reader can judge it. The private scores, released afterwards, show the same ordering, so the drift was real rather than an artefact of the public split: removing it costs about 0.08 on the private score (8.131 vs 8.054).

![Fig. 5](paper/fig/fig05_drift.png)

***Fig. 5.** Submissions identical except for the seen-ZIP level (blend11 family), public (left) and private (right). Both leaderboards prefer a drift of about −0.045 on the logit scale over no drift. The ×0.984 variant also scaled the new ZIP codes. Using the average of May and June instead of June alone was worse (public 8.325, private 8.092), and a regional rather than global drift added nothing (8.338 / 8.109).*

## V. Features: the ZIP number as a map

*Without coordinates, the ZIP number itself is the geography: neighbouring numbers are usually neighbouring places.*

All features come from the competition columns. They fall into five families (Table II). The label-free families describe a ZIP code *relative to its surroundings*; the label families summarise the labels of nearby ZIP codes and are always computed out-of-fold.

**Table II.** Feature families

| Family | Uses labels | What it contains | Columns |
|---|---|---|---:|
| `base` | no | the 12 numeric columns, ZIP as an integer, state, rent × 12 / income | 15 |
| `rel` | no | each column minus its ZIP3 mean and its metro mean, over all July rows; group sizes | 26 |
| `rel2` | no | each column minus its city mean, state mean and the mean of the 10 nearest ZIP numbers; four ratios | 40 |
| `lab` | yes, out-of-fold | label means of the 1–50 nearest labelled ZIP numbers (plain and distance-weighted), their spread; smoothed target encodings [11] of ZIP3, ZIP2, metro, city, state | ~29 |
| `gwr` | yes, out-of-fold | geographically weighted ridge: a local regression on the 30 and 100 nearest labelled ZIP numbers, its prediction and residual [5] | 4 |

Table III shows how the families earned their place, all with the same LightGBM model and five-fold CV. The relative features were worth as much as the label features, and bounding the output — fitting the share in [0, 1] with a cross-entropy objective instead of plain squared error — was a free 0.14.

**Table III.** Building the single-model baseline (LightGBM, 5-fold new-ZIP CV RMSE)

| Step | RMSE | Δ |
|---|---:|---:|
| Raw features + ZIP integer + state (`base`) | 12.491 | |
| + relative to ZIP3 / metro (`rel`) | 11.788 | −0.703 |
| + neighbour label features (`lab`) | 11.509 | −0.279 |
| Cross-entropy objective on y/100 | 11.366 | −0.143 |
| Tuned: lr 0.015, 3,000 trees, column 0.6 | 11.280 | −0.086 |
| + city / state / 10-nearest relative (`rel2`) | 11.264 | −0.016 |
| + geographically weighted ridge (`gwr`) | 11.225 | −0.039 |
| Inner folds 10 for label features | 11.157 | −0.068 |
| **Extra-trees splitting, lr 0.01, 5,000 trees** | **10.959** | **−0.198** |

## VI. Models

*Trees were the baseline; the neighbour-attention network was the step change; a pretrained model was the last missing piece.*

### A. Gradient-boosted trees and MLPs

LightGBM [3] with a cross-entropy objective on y/100, learning rate 0.015, 3,000 trees and column subsampling 0.6 is the tree member. Extra-trees splitting [4] helped trees alone (10.96) but added nothing to the final blend. A plain multilayer perceptron on quantile-normalised inputs with learned ZIP3, state and metro embeddings reached 10.69 and was a strong member of earlier blends; once the attention networks and TabPFN arrived its weight fell to zero.

### B. Neighbour-attention network

Label features compress the neighbourhood into fixed averages. The network instead looks at each neighbour individually and decides how much its label is worth (Fig. 6). For a query ZIP code it takes the K = 32 nearest *labelled* ZIP numbers, never itself. Every neighbour becomes a token that carries the encodings of both ZIP codes, their difference, the neighbour's June label, the log distance in ZIP numbers and four flags for shared ZIP3, metro, city and state. A small network maps each token to an attention logit and a value vector; the attention-weighted sum of values, joined with the query's own encoding and embeddings, goes through a head and a sigmoid scaled to 100.

![Fig. 6](paper/fig/fig06_attention.svg)

***Fig. 6.** Neighbour-attention network. Unlike a fixed k-nearest-neighbour average, the pair network can down-weight a close neighbour that looks different (another city, a different household mix) and up-weight a farther one that looks alike. It is an attention mechanism [6] over a variable neighbourhood, trained with AdamW [7] and a one-cycle schedule [8] for 250 epochs.*

Two findings made it work. Long training: 60 epochs gave 10.95, 100 gave 10.67, and 150–250 with embeddings gave 10.47, while longer training kept adding diversity to the blend even when the single model stopped improving. And neighbour dropout: hiding a random quarter of the tokens during training regularises the network and simulates sparser neighbourhoods; the width-64 version with dropout became the best single network in the final blend.

### C. TabPFN v2

TabPFN [1], [2] is a transformer pretrained only on synthetic tables; it fits a new dataset by reading the training rows in context instead of by gradient descent. We ran the public v2 weights locally with eight estimators on the label-free features. Alone it is unremarkable (10.66, about the level of a tuned MLP). In the blend it is the largest member — Section VII explains why.

**Table IV.** The seven final members (10-fold CV, mean over three fold splits)

| Member | Model | Inputs | Single RMSE | Blend weight |
|---|---|---|---:|---:|
| **TabPFN v2** | pretrained transformer, 8 estimators | base, rel, rel2 | **10.66** | **0.27** |
| Attention + labels | width 256, embeddings, 250 epochs | base, rel, rel2 + lab, gwr | 10.73 | 0.16 |
| Attention | width 256, 250 epochs | base, rel, rel2 | 10.66 | 0.13 |
| Attention, dropout | width 64, embeddings, 25% neighbour dropout | base, rel, rel2 | 10.45 | 0.12 |
| Attention + embeddings | width 256, ZIP3/metro/state embeddings | base, rel, rel2 | 10.58 | 0.11 |
| LightGBM | cross-entropy, 3,000 trees | base, lab | 11.56 | 0.11 |
| Attention, narrow | width 128, 250 epochs | base, rel, rel2 | 10.49 | 0.09 |
| **Blend** | non-negative least squares | all | **9.98** | 1.00 |

## VII. Ensemble: diversity beats strength

*The weakest single network was never the problem; the most similar ones were.*

Weights come from non-negative least squares on out-of-fold predictions [9], [10], normalised to sum to one. They are fitted on the three fold splits stacked, so that a member cannot look better merely because its predictions were averaged over splits — an artefact that had inflated earlier blends. With weights fitted on four fifths of the ZIP codes and scored on the rest, the blend reaches 9.986; with all ZIP codes, 9.977. An equal-weight average gives 9.999, so the weighting matters less than the choice of members.

![Fig. 7](paper/fig/fig07_strength_weight.png)

***Fig. 7.** Strength versus weight. TabPFN is neither the best nor the worst single model but receives the largest weight; the best single network (w64, dropout) receives an average weight.*

![Fig. 8](paper/fig/fig08_error_correlation.png)

***Fig. 8.** Correlation of out-of-fold errors between members (fold split 0). The five attention networks make nearly the same mistakes (0.87–0.96). TabPFN and LightGBM err differently (0.73–0.86), which is what an ensemble pays for.*

This explains the shape of the project's late phase. More than ten further attention-network variants (different widths, neighbour counts, multi-head attention, unlabelled context tokens) each improved or matched the best single network and each added almost nothing to the blend. Adding TabPFN, with a different inductive bias, cut the nested CV by 0.056 at once — the biggest gain since moving to ten folds.

**Seed averaging.** Each member's test prediction averages its three full-data fits from the CV runs and ten more fits with fresh seeds. Seeds alone moved a member's test predictions by about 0.9 points per ZIP code; averaging thirteen runs reduces this noise to roughly 0.2 in the blend, worth an estimated 0.005–0.01 on the score.

## VIII. Results

*Twenty-eight submissions; the private leaderboard confirmed the final choice and showed how noisy the public one was.*

![Fig. 9](paper/fig/fig09_submissions.png)

***Fig. 9.** The main submissions in the order they were made. The large steps are the move to July features (base0), bounded objectives and relative features (blend1–3), fold-seed averaging (blend4), the neighbour-attention network (blend8), the July drift (blend11_lgt) and TabPFN (blend19_tb). Private scores sit 0.2–0.6 below public throughout.*

![Fig. 10](paper/fig/fig10_public_private.png)

***Fig. 10.** Public against private score for the 19 best submissions (correlation 0.996 over all 28, but only 0.72 among these 19). Within that cluster the public order was a weak guide: several blends with better CV lost on public and on private, and only the TabPFN blend won on CV, public and private alike.*

![Fig. 11](paper/fig/fig11_leaderboard.png)

***Fig. 11.** Final public scores of all 162 teams, with ours marked. The field splits: 27 teams below 6 and a bulk from 8 to 12 (median 9.75). Our analysis of what the competition files can support (Section IX) suggests sub-6 scores need information we did not have; we cannot tell how they were obtained.*

**Table V.** Selected submissions (new-ZIP CV uses the protocol of its time; private scores revealed after the deadline)

| Submission | What changed | CV new | Public | Private |
|---|---|---:|---:|---:|
| base0 | seen = June; LightGBM on raw features, July → June | 12.49 | 10.938 | 10.440 |
| blend1 | bounded objectives, rel / rel2, CatBoost + XGBoost | 11.17 | 9.568 | 8.951 |
| blend2 | + MLP | 10.71 | 8.906 | 8.478 |
| blend3 | tuned MLPs + label features with inner folds | 10.62 | 8.835 | 8.478 |
| blend4 | averaging over three fold seeds | 10.43 | 8.746 | 8.385 |
| blend7 | metro-embedding MLP | 10.40 | 8.759 | 8.397 |
| blend8 | + neighbour-attention networks | 10.11 | 8.352 | 8.143 |
| blend9 | attention nets over three fold seeds | 10.06 | 8.350 | 8.146 |
| blend11 | + embedding / narrow attention nets | 10.02 | 8.336 | 8.110 |
| blend11_lgt | + July drift (logit −0.042) | 10.02 | 8.295 | 8.054 |
| blend17 | split-wise weights, 23 members, drift −0.048 | 10.17 | 8.336 | 8.085 |
| blend18p | 10 folds, equal-batch fix, 8 members | 10.04 | 8.362 | 8.084 |
| **blend19_tb** | **+ TabPFN v2, 7 members, 10 extra seeds** | **9.99** | **8.277** | **7.999** |

## IX. Where the remaining error lives

*Small, rural ZIP codes and a handful of large misses; not distance to the nearest labelled ZIP.*

All analyses use the final blend's out-of-fold predictions on fold split 0 (RMSE 9.92). The worst 10% of ZIP codes account for 57% of the squared error.

![Fig. 12](paper/fig/fig12_error_anatomy.png)

***Fig. 12.** (a) RMSE by household sample size, in eight equal groups: the smallest ZIP codes (151–4,300 households) are 60% harder than the largest. Sampling noise in the label cannot explain this — with a median of 9,445 households it is 0.3–0.8 points; small ZIP codes are simply more idiosyncratic. (b) RMSE by distance, in ZIP numbers, to the nearest labelled ZIP code (counts in brackets): there is no trend, which is why adding more neighbourhood context stopped paying off (Section X). (c) The six easiest and six hardest states with at least 60 ZIP codes: California and Washington are predicted to within 7 points, Texas and Connecticut to about 12.5.*

![Fig. 13](paper/fig/fig15_calibration.png)

***Fig. 13.** Prediction against truth (900 random ZIP codes) with decile means in red. The blend is calibrated — mean truth matches mean prediction in every decile — yet shrinks toward the middle when grouped by truth: ZIP codes with true value above 90 are under-predicted by 8.9 points on average, those below 10 over-predicted by 3.8. That is the expected behaviour of a noisy but unbiased predictor, not a correctable bias.*

## X. What did not work, and one bug that taught something

*Most ideas failed. Recording them is part of the result.*

**Table VI.** Negative results (new-ZIP CV; "blend" means the change in nested blend CV)

| Idea | Result | Reading |
|---|---|---|
| Stacking (LightGBM on member predictions) | 10.077 vs 10.020 (NNLS) | more flexible combiner overfits 6,830 rows |
| Pairwise-difference trees (predict y_query − y_neighbour) | 11.76 single, blend ±0.001 | same information as the attention net, worse model |
| Transformer layer across neighbour tokens | 11.26 | neighbours do not need to talk to each other |
| Multi-head attention | 10.55 vs 10.47 | one head is enough for a scalar target |
| Unlabelled neighbours as context tokens | blend −0.0003 | neighbourhood features already carry it (Fig. 12b) |
| Feature-similar extra neighbours (same state) | 10.52 vs 10.47 | ZIP-number neighbours are the useful ones |
| Feature-space k-NN label means | 11.53 vs 11.51 | duplicates gwr |
| Label noise added to neighbour labels | 0 blend weight | labels are already precise (binomial sd < 1) |
| Average of May and June as target | 11.520 vs 11.509 | June alone is the better anchor |
| CatBoost with native high-cardinality categoricals | 11.34, 0 weight | target statistics duplicate lab |
| Blend recalibration (linear, isotonic, intercept) | slope 0.99, no gain | the blend is already calibrated (Fig. 13) |
| Weights per distance-to-labelled-ZIP bin | ≤ 0.008, selection-optimistic | no distance effect to exploit |

> **The three-row batch.** When the MLPs moved to ten folds, a label-free MLP got *worse* with more training data (10.72 → 10.95). The cause was arithmetic: a ten-fold training set has 6,147 rows, which is 24 batches of 256 plus **3**. Every epoch ended with a three-row batch whose gradient was roughly 85 times noisier than normal, and Adam turned it into a large step. Splitting each epoch into equal-sized batches fixed it (10.63). The same tail had silently regularised the attention networks' out-of-fold predictions but not their full-data test predictions, so the first ten-fold blend was rebuilt from scratch. The lesson: when a model gets worse with more data, look at the training loop before the model.

## XI. Discussion and limitations

*What generalises from this, and what a reader should discount.*

**What generalises.** Split a mixed objective into its parts and solve each with the simplest thing that works; persistence was unbeatable for seen ZIP codes. Make validation imitate the test down to the density of labelled neighbours. When an ensemble plateaus, add a model that thinks differently rather than another variant of the strongest one.

**The public leaderboard.** With about 500 new ZIP codes, two blends whose predictions differ by one point per ZIP code cannot be separated publicly (standard error ≈ 0.045). We still lost several rounds to it: blends with better CV were worse on both leaderboards after blend11. Our reading is that CV gains from more attention-network variants were partly cross-split artefacts that did not transfer, while TabPFN's gain did.

**Limitations.** (1) The July drift was tuned on public scores (Section IV); with the data-only value the private score would be a few hundredths worse; Fig. 5 brackets it between 8.054 and 8.131. (2) Neural training on GPUs is not bit-reproducible; rebuilding the submission from the saved predictions is exact, a full retrain matches to seed noise (≈ ±0.02). (3) The library versions of the original GPU environment were not recorded. (4) The ZIP number is a crude map: ZIP codes far apart in number can be neighbours on the ground, and the reverse.

## XII. Conclusion

Two months of data and no coordinates are enough for a ZIP-level affordability model accurate to about ten points on unseen ZIP codes and about one and a half points on seen ones. Persistence handles the known ZIP codes; a neighbour-attention network over the ZIP-number line, a pretrained tabular model and gradient-boosted trees handle the unknown. The final submission scored 7.999 on the private leaderboard. Code, the exact commands behind all 91 model runs and their saved predictions are public.

*Compliance:* only `train.csv`, `test.csv` and `sample_submission.csv` were used. TabPFN v2 is used under the Prior Labs License (Apache-2.0 with attribution): built with TabPFN.

## References

1. N. Hollmann, S. Müller, L. Purucker, A. Krishnakumar, M. Körfer, S. B. Hoo, R. T. Schirrmeister, F. Hutter, "Accurate predictions on small data with a tabular foundation model," *Nature*, vol. 637, pp. 319–326, 2025.
2. N. Hollmann, S. Müller, K. Eggensperger, F. Hutter, "TabPFN: A transformer that solves small tabular classification problems in a second," in *Proc. ICLR*, 2023.
3. G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in *Proc. NeurIPS*, 2017.
4. P. Geurts, D. Ernst, L. Wehenkel, "Extremely randomized trees," *Machine Learning*, vol. 63, pp. 3–42, 2006.
5. A. S. Fotheringham, C. Brunsdon, M. Charlton, *Geographically Weighted Regression*. Chichester: Wiley, 2002.
6. A. Vaswani et al., "Attention is all you need," in *Proc. NeurIPS*, 2017.
7. I. Loshchilov, F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
8. L. N. Smith, N. Topin, "Super-convergence: very fast training of neural networks using large learning rates," in *Proc. SPIE*, vol. 11006, 2019.
9. C. L. Lawson, R. J. Hanson, *Solving Least Squares Problems*. Englewood Cliffs: Prentice-Hall, 1974.
10. L. Breiman, "Stacked regressions," *Machine Learning*, vol. 24, pp. 49–64, 1996.
11. D. Micci-Barreca, "A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems," *SIGKDD Explorations*, vol. 3, no. 1, 2001.

---

*All numbers are computed from the project's saved out-of-fold and test predictions (`oof/`), its run log (`oof/scores.tsv`, `EXPERIMENTS.md`) and the competition's submission history. Figures: `python paper/make_figures.py` from `paper/stats.json`. Reproduction steps: [README.md](README.md).*
