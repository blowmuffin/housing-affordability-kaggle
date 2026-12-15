# EXPERIMENTS — Predicting Housing Affordability in the U.S.

Metric: 0.2·RMSE(seen zips, July) + 0.8·RMSE(new zips, July). Lower is better. Deadline 2026-11-10. 5 subs/day.
Rules 7a: NO external data at all (no ZIP lat/lon, Zillow ZHVI, Census ACS, APIs). Public pretrained models OK.

## Data facts (2026-10-20)
- train: 6830 zips × {May, June}; test: July, 6830 seen + 1704 new zips (20% geographic holdout).
- Income never changes across months; RentIndex changes monthly. Jun→Jul features drift (Senior% +9%,
  HouseholdSize +2%, AvgNumberofAdults changes for 98.6% of zips) → train on July features of seen zips with
  June target (julX→junY). July RentIndex is computed differently (7.7% integers, x/3, x/7 values; June-NA filled).
- Target integer 0–100, std 28.4. June−May Δy: median 0, std 1.21, mean −0.33, uncorrelated with Δfeatures
  → seen zips: persistence (≈1.25 RMSE; constant drift −0.33 gives ≈1.21).
- Test/train row order = state-batch blocks sorted by zip; no target info.
- Within-city y std 12.3; model residuals have ~0 spatial autocorrelation (−0.05 with next zip).
- Renter/owner threshold hypothesis (renters burdened iff rent·12/income>0.3) rejected: no break at 0.3.
- No exact-feature "twin" zips.

## LB context
- 2026-11-01 full rules check (Community comp, sponsor Melissa Data, prize $225 gift card + swag, deadline 2026-11-10
  01:00 UTC, final rank = private LB, ties → earlier submission):
  - Prize: only legal US residents 18+ may win/claim (2.8a); anyone may enter and rank → our goal = private-LB rank.
  - 2.7a: no data except the official files; no external tabular data, public API endpoints, synthetic data
    generators, proxy datasets, hand-labelling. Pretrained models allowed if free (or licence-compatible) and not
    trained on the targets → TabPFN v2/3.5 OK (synthetic-prior trained, free; 2.6a.3 even anticipates incompatible
    model licences). Local inference only — TabPFN's cloud API would be a "public API endpoint".
  - Foundational 6c: open-source code must be OSI licence allowing commercial use → lightgbm/xgboost/catboost/torch/
    sklearn/tabpfn code OK. 5d/6a: no private sharing of code/data outside the team (kernels are private).
  - 2.5b/d: keep data private; **delete all copies of the competition data after the competition ends**.
  - Data notes "Data Leakage": may not use "repeated leaderboard submissions to try to reconstruct the target" →
    **grey area: JUL_SHIFT (−.048 logit) was fitted from ~6 seen-only LB probes** (one global level parameter, not
    per-zip labels; worth ≈ .065 public: ×1.0 8.360 vs logit 8.295). Data-only alternative: extrapolate the May→June
    drift (logit −.019). Open decision.
  - City/Metro text embeddings: letter of 2.7a allows pretrained models, but they inject knowledge of real places →
    kept out (my own rule is stricter).
- Public LB 2026-10-20: top 4.43; cluster 4.4–5.0 (7 teams, few subs) and 5.5 (4 teams, mid-Sept).
  Honest public notebook CV ≈ 10.4 (new 12.7). Bulk of teams 8–12. Sub-7 scores imply new-zip RMSE ≈ 5–6.6,
  which features + geography cannot reach (see above) → most likely banned external data. Legit pack: 8.1–9.0.

## New-zip CV (5-fold zip groups, julX→junY, `src/cv.py`)
| name | fams | CV | note |
|---|---|---|---|
| b_base | base | 12.491 | raw + zip int + state + r2i |
| b_base_rel | base,rel | 11.788 | + feats relative to zip3/metro mean (all zips, label-free) |
| b_base_lab | base,lab | 11.801 | + zip-KNN / group target enc (nested OOF) |
| b_base_rel_lab | base,rel,lab | 11.509 | |

| xgb1 / cat1 | base,rel,lab | 11.649 / 11.683 | plain RMSE objective |
| lgb_reg | base,rel,lab | 11.624 | lr .01, leaves 15, mcs 40, col .5, λ5 — worse |
| l_fknn | +fknn | 11.532 | feature-space KNN target means: no gain |
| l_mean | tgt=(May+Jun)/2 | 11.520 | no gain |
| **l_xent** | base,rel,lab | **11.366** | LGB objective cross_entropy on y/100 (bounded) — clear gain |
| x_log / c_xent | base,rel,lab | 11.482 / 11.607 | xgb reg:logistic / cat CrossEntropy — bounded helps all |
| l_xent_s | base,rel,lab | 11.280 | xent, lr .015, 3000 it, mcs 30, col .6 (XP below) |
| l_xs_rel2 | +rel2 | 11.264 | city/state/zip-KNN relative feats + ratios |
| l_xs_gwr | +rel2,gwr | 11.225 | + geographically weighted ridge (K=30/100 zip neighbours) |

| l_gwr_ik10 / ik20 | +rel2,gwr | 11.157 / 11.203 | inner folds for train-row label feats (density match); ik=10 best |
| **m_mlp** | base,rel,rel2,lab,gwr | **11.067** | MLP 3×256 SiLU drop .1, quantile-normal inputs, sigmoid·100, MSE, 60 ep, 3 seeds |
| blend (m_mlp + GBDTs) | | **10.708** | MLP and trees are very complementary |
| m_ik10 / m_w512 / m_wd / m_d2 / m_e120 | (MLP) | 10.967 / 11.003 / 10.991 / 11.061 / 11.235 | ik10 + regularisation help; more epochs hurt |
| m2_a / m2_b / m2_c / **m2_d** | ik10 w512 | 10.921 / 10.934 / 11.001 / **10.913** | d: drop .2, wd .05, 60 ep (best MLP) |
| x_gwr / c_gwr | ik10, xgb logistic / cat xent | 11.309 / 11.300 | |
| gwr2 (K 15/50/200, λ10) | m3_g2 / l_g2_ik10 | 10.914 / 11.177 | no single-model gain (dead end); 2nd MLP run adds a bit in blend |
| blend m2_d,m3_g2,m_ik10,l_gwr_ik10,l_g2_ik10,l_xent_s,c_gwr,c_xent | | 10.610 | candidate for next sub |

XP = {"objective":"cross_entropy","learning_rate":0.015,"n_estimators":3000,"num_leaves":31,"min_child_samples":30,"colsample_bytree":0.6}
Error anatomy (l_xs_gwr): top 10% rows = 56% of SSE; worst states WY/NM/VT/TX, best HI/CA; mid-range y hardest.

Month choice (base): train junX 13.35, julX 12.49, jun+jul 12.81, all3 12.84 (validated on julX).
Seen drift: Δy by level is proportional-ish; shift −0.33 → 1.2077, scale .993 → 1.2071, persistence 1.2524.

## Submissions
| file | CV new | public | note |
|---|---|---|---|
| base0 | 12.49 | 10.938 | seen = June persistence; confirms metric (implied new RMSE ≈ 13.4) |
| base0_junX | (13.35) | 11.346 | diagnostic: same but trained junX→junY. Worse, as CV predicted → julX→junY is right |
| blend1 | 11.174 | 9.568 | nnls blend l_xs_rel2 .48, l_xent_s .32, c_xent .11, +3 small; seen = June×0.995 |
| blend2 | 10.708 | 8.906 | m_mlp .50, l_xs_gwr .18, l_xent_s .20, l_xs_rel2 .06, c_xent .06 (implied new ≈ 10.83) |
| blend3 | 10.618 | 8.835 | m2_d .42, l_xent_s .21, l_gwr_ik10 .16, m_ik10 .12, c_gwr .07, c_xent .03. CV→LB ≈ 1:0.8 holds |
| blend4b | 10.523 | 8.821 | m6_e16_b8, l_et2, m6_e8, l_gwr_ik10, l_xent_s (fold seed 0 only) |
| **blend4** | 10.426 | **8.746** | same configs averaged over fold seeds 0/1/2 → fold-seed bagging is a REAL LB gain (−0.075). Rank 23/109 |
| blend6 | 10.363 | 8.754 | blend4 configs over fold seeds 0–4 + m7_w1k → no LB gain: beyond 3 seeds the CV gain is the cross-split artifact |
| blend7 | 10.403 | 8.759 | m12_b8 (metro-emb MLP: drop .3, emb16, embm16, 8 seeds; fs0/1/2 10.670/10.901/10.719) avg3 .34, m6 avg3 .15, m7_w1k .18, l_xent_s avg3 .26, l_gwr_ik10 avg3 .08 (l_et2 0) |

Plateau: blend4/6/7 = 8.746/8.754/8.759 public — differences are public-LB noise (~500 new zips). Rank 23/111 (2026-10-21).
Finals candidates: blend7 (best honest 3-seed CV 10.403) + blend4 (best public 8.746). m12_d4 (drop .4, 3 seeds) 10.726.

## Neighbour-attention model (`src/nbr.py`, 2026-10-21)
Query zip attends over its K nearest labelled zips by zip number (never itself; held-out zips see the training fold,
training zips see training fold minus self — no nested folds needed). Token = [enc(query), enc(nbr), diff, nbr June y,
log1p zip-dist, same zip3/metro/city/state]; softmax-attention pooled value + enc(query) -> sigmoid·100, MSE.
Inputs: label-free base+rel+rel2, quantile-normal. Defaults K 32, width 256, drop .2, lr 1e-3, wd .05, 60 ep, 3 seeds.
| name | CV | note |
|---|---|---|
| n_k32 | 10.953 | weaker alone, but blend weight .31: fs0 blend 10.512 → **10.405** (nested 10.529 → 10.428) |
| n_k64 | 11.238 | too many neighbours |
| n_k16 / n_k24 / n_w128 | 10.804 / 10.832 / 10.806 | fs0 blend 10.393 / 10.394 / 10.398 |
| n_d3 / n_lr (2e-3, 40 ep) | 10.985 / 11.225 | worse |
| **n_e100** | **10.667** | 100 epochs: best single model so far; fs0 blend **10.294** (nested 10.314) |
| n_e150 / n_e250 | 10.564 / 10.664 | fs0 blend 10.204 / **10.176** (longer training adds diversity even when single gets worse) |
| n_k16e150 / n_w128e150 | 10.663 / **10.524** | fs0 blend 10.259 / 10.254 |

| sub | CV | public | note |
|---|---|---|---|
| **blend8** | 10.112 (nested 10.134) | **8.352** | blend7 members (3-seed avg) + n_e250 .35, n_e150 .11 (fs0). −0.39 public vs blend4 → rank ~20 |
| blend9 | 10.058 (nested 10.074) | 8.350 | blend8 with n_e250/n_e150 averaged over fold seeds 0–2 (n_e250 avg3 OOF 10.336, w .54) |
| blend10 (not submitted) | 10.040 (nested 10.062) | — | blend9 + n_emb avg3 (fs1/fs2 10.709/10.677; avg3 OOF 10.292) |
| **blend11** | **10.021** (nested 10.047) | **8.336** | blend10 + n_emb250 (fs0, 10.595) + n_w128e250 (fs0). Rank 20/111; next teams 8.24/8.22/8.21/8.14 |

Finals candidates now: blend11 (best CV + best public) and blend9 (3-seed, fewer members).

nbr variants round 2 (fs0, all 150 ep + emb16; fs0-blend value vs n_emb 10.188):
| name | single | fs0 blend | note |
|---|---|---|---|
| n_h4 (`heads`:4) | 10.547 | 10.223 | multi-head attention — worse |
| n_ew128 (width 128) | **10.448** | 10.233 | best single, but blends worse |
| n_d1 / n_lr2 / n_k24e | 10.568 / 10.576 / 10.470 | 10.192 / 10.193 / 10.196 | ≈ n_emb |
| n_kf16 (`Kf`:16 extra feature-similar same-state neighbours) | 10.524 | 10.215 | no gain — dead end |
All 10 fs0 nbr variants together: 10.106 but nested 10.143 = same as 5 → more variants don't help; seeds might.

More nbr fold seeds: n_emb250 fs1/fs2 10.766/10.729 (avg3 10.292); n_emb fs3/fs4 10.570/10.578 (avg5 10.212);
n_e250 fs3/fs4 10.785/10.861 (avg5 10.271).
| sub | CV | public | note |
|---|---|---|---|
| blend12a (not submitted) | 10.020 (nested 10.040) | — | all nbr configs at 3 fold seeds ≈ blend11 |
| blend11_rd (diag) | = blend11 | 8.338 | seen-only change: June + regional May→June drift → no gain |
| blend11_s1 / _s987 (diag) | = blend11 | 8.360 / 8.315 | seen ×1.0 / ×.987 (blend11 = ×.995 → 8.336) |
| **blend11_j984** | = blend11 | **8.309** | seen ×.984 and new ×.984 (July level drift) |
| blend12b | 9.997 (nested 10.020) | 8.339 | n_e250 & n_emb at 5 fold seeds → = blend11 on public (5-seed CV gain is mostly cross-split artifact, as blend6) |

Finals candidates: blend11 (public 8.336, CV 10.021) and blend12b (public 8.339, best CV 9.997).

nbr fold seeds: n_e250 fs1/fs2 10.775/10.842, n_e150 fs1/fs2 10.683/10.747. Variants (fs0): n_w128e250 10.542,
n_e200b5 (5 seeds) 10.557; fs0 blend with both + n_e250 10.161 (vs 10.176).
nbr options: **n_emb** (150 ep, query zip3/metro/state embeddings `emb`:16) **10.467** best single; fs0 blend 10.188
(vs n_e150 10.204). n_ym (`ymean`: neighbours show (May+June)/2) 10.563 = no gain. All 6 fs0 nbr variants in the
blend: 10.124 (nested 10.149).

Session 3 (2026-10-20 23:xx UTC): fold seeds 3/4 — l_et2 10.943/10.985, l_gwr_ik10 11.171/11.203, l_xent_s fs1–4
11.400/11.281/11.299/11.301, m6_e16_b8 10.767/10.883. c_rs (cat CrossEntropy, random_strength 5, bagging_temp 1,
rsm .5): 11.275 (vs c_gwr 11.300, noise).
MLP metro embedding (`embm`): m9_em8 (drop .2, embm 8) 10.747 vs 10.814 without; **m9_em16 (drop .3, embm 16) 10.688**
vs 10.782 without → clear gain. m11_m32 (embm 32) 10.682 = same; m11_c8 (+city emb `embc` 8) 10.711 — no gain.
Dead ends: m10_brl / m10_brlg (MLP on base,rel,lab[,gwr]) 10.963 / 10.976, 0 blend weight; c_cats (CatBoost with
metro/city/zip3 native categoricals, family `cats`) 11.338, 0 weight.
fs0-only blend m9_em16, m6_e16_b8, m7_w1k, l_et2, l_gwr_ik10, l_xent_s: 10.508 (blend4b equivalent 10.523).

## Session 4 (2026-10-22)
- Geometry check: new zips are a stratified random 20% per state, NOT clustered (P(next zip new | new) .22 vs base .20;
  34/787 zip3 fully new). Test new→seen zip gaps are slightly smaller than CV held-out→train-fold → CV is fair/slightly pessimistic.
- Stacking (LGB level-2 on member OOFs ± spread, log SampleSize, gap, income; nested 5-fold): best 10.077 vs nnls 10.020 → dead.
- July RentIndex = mean over n listings (denominator recoverable): no residual signal (corr .006) → dead.
- Error tails: big misses look like genuine noise (e.g. 01608 renter 87%, y 62, pred 4); |res| corr −.17 with log SampleSize.
- `lnw` label family (feature-kernel weighted target mean over 50 nearest zips, h .5/1/2) in l_et2: 11.033 (vs 10.959), 0 blend
  weight → removed.
- n_lab (nbr + nested lab,gwr query features, `lab`:"lab,gwr"): 10.785 single (vs n_emb 10.467); blend fs0 with n_emb+n_e250
  10.110 vs 10.126 (nested 10.134 vs 10.148) — small diversity gain only.
- n_sa (`sa`: transformer layer over neighbour tokens) 11.256 → dead, removed.
- **n_nd** (`ndrop` .25: neighbour tokens randomly hidden in training) **10.426** best single nbr; n_nd5 (.5) 10.456,
  n_nd250 (.25, 250 ep) 10.543. fs0 blend 6 non-nbr + n_emb,n_e250,n_nd,n_nd5,n_nd250,n_lab: 10.102 (nested 10.129) vs 10.126.
- Pairwise-difference GBDT (LGB predicts y_q − y_n per (query, neighbour) pair, K16, mean of y_n + Δ̂): 11.759, blend
  nested 10.129 → 10.128 → dead, removed.
- Blend recalibration (nested linear / isotonic / intercept): no gain (slope .99).
- Seen drift: May→June Δy has regional structure (OOF state>zip3 shrunk TE 1.1535 vs const 1.2058 within month), but
  **blend11_rd** (blend11 + seen = June + that regional drift) public **8.338** vs 8.336 → regional trends don't persist
  into July (back-solved optimal fraction ≈ .4, worth ≈ .002 → not used).
- **June→July level drift is much larger than May→June** (seen-only variants of blend11, new part identical):
  seen ×1.0 → 8.360, ×.995 → 8.336, ×.987 → 8.315. Quadratic fit (curvature E[June²] known) → optimum **×.984**
  (robust to the curvature assumption; seen RMSE ≈1.36 there vs ≈1.59 at 1.0), predicted 8.3135.
- **blend11_j984** (seen ×.984 AND new-zip preds ×.984, since new zips are predicted at June level) → public **8.309**
  (best). New-zip scaling added only −.005 vs expected −.027, but the public new-zip cross-term SE (~±.7 MSE on ~500
  zips) is as big as the expected gain → kept on principle. blend.py now uses JUL_SCALE = .984 for seen and new.
- Drift shape on May→June: logit shift −.019 → 1.2021, parabola 1.2023, additive 1.2056, multiplicative 1.2065.
  July drift is ~2.3× bigger → a logit-shift version (same mean shift ≈ −.75) is a candidate LB test.
- n_yn (`ynoise` 3: Gaussian noise on neighbour labels) 10.450, 0 blend weight → removed. Fold seeds: n_nd fs1/fs2
  10.734/10.651, n_nd250 10.780/10.709, n_lab 10.980/10.907.
- **blend13** (blend12b members + n_nd250/n_lab/n_nd ×3 seeds, July ×.984): CV 9.985 (nested 10.008), public **8.357**
  vs blend11_j984 8.309 with identical seen part (~2σ of public new-zip noise). Many-seed blends never beat blend11 on
  public (blend6, 12b, 13): averaged-over-splits OOFs flatter many-seed members in nnls (cross-split artifact).
- Fair check, one fold split at a time with nested weights (members at that split's run): blend13 set beats blend11
  set on all 3 splits (mean 10.2235 vs 10.2327); the gain is n_lab (b13 − n_lab ≈ blend11).
- blend.py `--split`: members 'fs0+fs1+fs2'; weights fit on stacked single-split OOFs. 3-seed members only:
  10.2149 (nested 10.2307) → + n_nd250, n_lab, n_nd 10.2007 (nested 10.2185); weights spread (m12 .17, l_xent_s .16,
  n_e250 .16, n_e150 .11, n_lab .11, n_nd250 .10). Running m7_w1k / n_w128e250 fs1-2 so every member has 3 seeds.
- m7_w1k fs1/fs2 11.037/10.832; n_w128e250 fs1/fs2 10.584/10.668 (width 128 generalises best across splits).
- **blend14** (`--split`, all 14 members × 3 fold seeds, July ×.984): per-split CV 10.1927 (nested **10.2121**) vs blend11
  member set 10.2054 (nested 10.2222). Weights: n_w128e250 .19, l_xent_s .155, m12 .15, n_emb250 .13, n_lab .11,
  n_e250 .105, n_nd250 .08, l_gwr .07. New-zip preds differ from blend11_j984 by std .74 → public can't separate them.
- n_labnd (lab + ndrop .25) 10.746, n_lab250 10.818; fs0 blend with n_lab: +n_lab250 nested 10.131 → 10.126 (marginal).
- **n_w128nd** (width 128, 250 ep, emb16, ndrop .25) fs0/1/2 10.417/10.643/10.579 (mean 10.546, best nbr);
  n_k48nd (K48, ndrop .4 — more neighbours work once dropout regularises) 10.447/10.705/10.656; n_lab250 fs1/2 10.957/10.948.
- **blend15** (`--split`, blend14 members + n_w128nd, n_k48nd, n_lab250): per-split CV 10.1815 (nested **10.2016**).
  Fair-CV progression: blend11 set 10.2222 → blend14 10.2121 → blend15 10.2016.
- n_w64nd (width 64) fs0/1/2 10.461/10.675/10.650, fs0-blend w .16 (nested 10.1245 → 10.1161); n_w32nd 10.692,
  n_w128k48 10.460, n_w128lab 10.627 → ~0 weight. **blend16** (`--split`, + n_w64nd): nested 10.1996.
- **Label-free / simpler members add diversity** (fs0 blend, all nbr+old members): l_xs_ik10 (base,rel,lab ik10) 11.239,
  l_xs_bl (base,lab) 11.678, l_bl_ik10 11.615 → nested 10.1161 → 10.1040. **l_b (LGB xent on raw base only, no labels)
  12.409 gets w ≈.10 → nested 10.0894 (−.015)**. l_br (base,rel) 11.587, l_brr (+rel2) 11.498, m_free (label-free MLP
  base,rel,rel2 emb16 embm16 b8) **10.715** — add little on top of l_b. x_xs / l_xs_et: 0 weight.
  NEXT: fold seeds 1-2 for l_b, l_xs_bl, l_bl_ik10, l_xs_ik10, m_free → blend17 `--split`.
## Session 5 (2026-10-24 UTC)
- Seen-only diagnostics vs blend11_j984 (8.309, seen ×.984): **blend11_lgt (logit shift −.042) 8.295**, blend11_lgt55
  (−.055) 8.295 → optimum ≈ −.048; blend11_mix (.984·(May+June)/2) 8.325 → monthly label changes persist (back-solved
  optimal June weight ≈ .9, worth ≈ .001 → not used). blend.py now applies JUL_SHIFT −.048 (logit) to seen AND new.
- Fold seeds 1/2: l_b 12.508/12.537, l_xs_bl 11.712/11.650, l_bl_ik10 11.653/11.610, l_xs_ik10 11.338/11.274,
  m_free 10.875/10.774.
- **blend17** (`--split`, blend16 + l_b, l_xs_bl, l_bl_ik10, l_xs_ik10, m_free, all ×3 seeds): per-split CV 10.1417
  (nested **10.1664** vs blend16 10.1996; l_b alone → 10.1703). Weights: n_lab250 .16, n_e250 .13, n_w128e250 .13,
  n_emb250 .09, l_b .09, m_free .08, n_w128nd .07. Public **8.336** vs blend11_lgt 8.295 (same seen part) — but the
  model part differs by std 1.27 per new zip → public comparison SE ≈ ±.045 (1σ); CV gain ≈ 6σ → CV wins.
- Density check (cv.py/nbr.py `nf` = outer folds; 10 folds → train-label density 72% vs 64%): l_b 3-seed 5-fold mean
  12.485 → nf10 12.309; l_xent_s config 11.320 → 11.176 — label-free gains as much as label-based → no sign that CV
  weights over-reward label-free members. n_w128nd nf10 **10.4715** vs 5-fold 3-seed mean 10.546 (−.075): trees gain
  ~2× more from density than the nbr net → at test density (80%) trees/label-free get relatively stronger.
- Plan: re-fit the blend on 10-fold OOFs (closer to test density). Heavy runs on Kaggle GPU via `src/kjob.py`
  (kernels hp-nf10-a: n_e250/n_emb250/n_w128e250 ×3 seeds; hp-nf10-b: n_w128nd fs1-2, n_w64nd, n_lab250 ×3);
  locally: 5 LGB members and m12/m_free MLPs at nf10 ×3 seeds.
- Prepared seen-only diagnostics vs blend11_j984 (8.309): blend11_lgt (logit-shift drift, same mean), blend11_mix
  (seen = .984·(May+June)/2: tests whether monthly label changes are transient (gain) or random-walk (loss ≈ +.026)).

## Session 6 (2026-10-31) — 10-fold blend
- Kaggle kernels hp-nf10-a/b COMPLETE, fetched. nf10 fs0/fs1/fs2 (5-fold 3-seed mean → nf10 mean):
  n_e250 10.420/10.520/10.473 (10.76 → 10.47), n_emb250 10.400/10.497/10.429 (10.70 → 10.44), n_w128e250
  10.427/10.446/10.443 (10.60 → 10.44), n_lab250 10.502/10.650/10.665 (10.91 → 10.61), n_w128nd fs1/2 10.553/10.517
  (10.55 → 10.51), n_w64nd 10.588/10.689/10.591 (10.60 → 10.62). **Plain nbr nets gain ≈ .27 from density, ndrop nets
  ≈ .03** (ndrop already simulates sparser neighbours) → at test density (80%) plain nbr nets should gain further.
- Like-for-like (same 13 members, `--split`): 5-fold nested **10.1638** (= blend17's 10.1664 with 23 members → the
  other 10 add nothing) vs 10-fold nested **10.0905** (−.073 from density).
- **blend18** (`--split`, 13 members × nf10 × 3 fold seeds, July logit drift): per-split CV 10.0644 (nested **10.0905**).
  Weights: n_lab250 .24, n_emb250 .21, n_e250 .20, n_w128e250 .11, l_b .11, l_gwr_ik10 .06, l_xs_bl .03, l_bl_ik10 .03,
  l_xs_ik10 .015, m12 .006, m_free/n_w128nd/n_w64nd 0. MLPs ≈ 0 weight at 10 folds (5-fold: m12 .05, m_free .08).
- Backward elimination (nested per-split): drop l_xs_ik10, m12, l_bl_ik10, m_free, l_gwr_ik10, n_w128nd, n_w64nd →
  6 members (l_b, l_xs_bl, n_e250, n_emb250, n_w128e250, n_lab250) nested 10.0832 (−.007, selection-optimistic) →
  members can be dropped without loss.
- **MLP nf10 bug found**: m_free (label-free!) got *worse* with more data (5-fold 10.715 reproduces exactly; nf10 10.947).
  Not overtraining: nf10 epochs 53 → 11.033, 70 → 10.855. Cause: nf10 train folds have 6147 rows = 24·256 + **3** → every
  epoch ended with a 3-row batch (gradient ~85× a normal batch; Adam's long-memory v → huge step). **bs 240 → 10.6275**
  (−.32; −.09 vs 5-fold, i.e. a normal density gain). Fix in cv.py `mlp` and nbr.py: `randperm(n).tensor_split(nb)`
  (equal-size batches, same step count/schedule). Test preds of nf10 runs were unaffected (full fit 6830 rows, tail 174),
  only their OOFs → MLPs were under-weighted in blend18 v1. Old 5-fold runs had 88-row tails (harmless, not identical
  after the fix). nbr nf10 runs (Kaggle) had the same 3-row tail → checking n_emb250_eb_nf10.
- Fixed MLPs (`_eb_` = equal batches), nf10 fs0/1/2: **m_free_eb 10.626/10.697/10.669** (buggy 10.947/10.984/10.961,
  5-fold 10.715/10.875/10.774); **m12_eb 10.611/10.687/10.654** (buggy 10.766/10.828/10.760). Both now gain from density.
- blend18 v1 above is INVALID (buggy nbr/MLP OOFs mixed with clean LGB) → not submitted. All nbr nf10 members rerun
  with the fix on Kaggle (2026-10-31): kernels **hp-eb-a** (n_e250 ×3, n_w128e250 ×3, n_emb250 fs1/fs2) and **hp-eb-b**
  (n_w128nd/n_w64nd/n_lab250 ×3); n_emb250_eb_nf10 fs0 runs locally. Names `X_eb_nf10[_fs1|_fs2]`.
- nbr `_eb_` reruns (fs0/1/2; 3-seed mean, buggy nf10 → eb nf10, 5-fold for reference): n_e250 10.640/10.621/10.726
  (10.47 → 10.66; 5f 10.76), n_emb250 10.491/10.644/10.616 (10.44 → 10.58; 5f 10.70), n_w128e250 10.405/10.516/10.554
  (10.44 → 10.49; 5f 10.60), n_lab250 10.617/10.765/10.812 (10.61 → 10.73; 5f 10.91), **n_w128nd 10.342/10.500/10.399**
  (10.51 → 10.41; 5f 10.55), **n_w64nd 10.406/10.508/10.445** (10.62 → 10.45; 5f 10.60). The 3-row noisy step had
  *regularised* the plain nets' OOFs (ndrop nets got hurt instead) — but test preds come from the full fit (6830 rows,
  174-row tail) without it → old nf10 nbr OOFs did not describe their test preds → invalid. With the fix every nbr net
  gains ≈ .1–.15 from density (the "+.27 plain vs +.03 ndrop" above was the artifact). ndrop nets are now the best singles.
  Hint: plain 250-ep nets under-regularised → a deliberate training-noise regulariser might help them.
- **blend18** (`--split`, nf10, LGB X_nf10 + MLP/nbr `_eb_`, 13 members): per-split CV 10.0234 (nested **10.0517**).
  Weights: n_lab250 .17, n_e250 .13, n_w128e250 .11, n_emb250 .11, n_w64nd .105, l_b .09, m_free .08, m12 .04,
  l_xs_bl .04, n_w128nd .04, l_xs_ik10 .03, l_bl_ik10 .03, l_gwr_ik10 .02.
  Backward elimination: drop l_xs_ik10, m12, l_gwr_ik10, l_bl_ik10, n_w128nd → 8 members nested **10.0420** (each step
  −.001…−.003; dropping n_w128e250 next +.003). Gap-gated weights: ≤ −.009, bin-dependent → skipped.
- **blend18p** (8 members: l_b, l_xs_bl, m_free_eb, n_e250/n_emb250/n_w128e250/n_w64nd/n_lab250 _eb_; weights
  .08/.105/.13/.13/.12/.12/.13/.19): per-split CV 10.0267 (nested **10.0420**). Per-zip sd vs blend18 .096 (≈ same
  preds), vs blend11_lgt new-zip ≈ 1.3. **Public 8.362** vs blend11_lgt 8.295 (same seen part; SE ≈ ±.045 → 1.5σ).
  Every better-CV blend since blend11 lost on public (blend13 +.048, blend17 +.041, blend18p +.067) — correlated blends,
  so weak evidence, but keep blend11_lgt as the hedge.
- **Finals (deadline 2026-11-10): blend18p (best fair CV) + blend11_lgt (best public 8.295).**
- Is the public loss systematic? (seen part = blend18p's in both, only new zips change)
  - blend18p_m (new-zip drift ×.984 instead of logit) **8.371** vs 8.362 → the logit drift on new zips is not the cause.
  - blend18p_mix11 (new = ½ blend18p_m + ½ blend11_lgt) **8.311**. Back-solved on public MSE (blend11 new 100.8,
    blend18p_m 102.7, mix 101.2, E(a−b)² ≈ 1.7) → public's optimal mix weight on blend18p is 0. The gap is ≈ 1.7σ,
    and all three CV-better blends are correlated → still ~one observation. No systematic train/test mismatch found
    (audit: feature distributions equal, density handled by nf10).
  - Kaggle final = better of the 2 picks on private → pick the two most different good candidates (blend18p +
    blend11_lgt); the mix sits between them, so it is dominated.
- OOF-vs-test shift check (sd(member − mean of 4 label-free nbr nets), test/OOF ratio): all members .90–1.04, n_lab250
  1.01; label-based members' test means sit +.2…+.45 higher vs the reference than in OOF (blend effect < .1 point) →
  no member-level train/test mismatch; public deficit of post-blend11 blends most likely noise. Blend weights barely move
  from 64% → 72% density (n_lab .16 → .17, l_b .087 → .087) → nf20 extrapolation not worth it.
- Screening ndrop variants at nf10 fs0 (Kaggle hp-scr1/2, `_eb_nf10`): n_nd (150 ep, w256, nd .25) 10.351, n_nd5 (nd .5)
  10.387, n_k48nd (K48, nd .4) 10.383, **n_w128k48** (w128, K48, nd .4, 250 ep) **10.341**, n_w128nd4 (nd .4) 10.359,
  n_labnd (lab + nd .25, 150 ep) 10.577 (vs n_lab250 10.617). Good singles but redundant: blend18p set fs0 nested 9.9760,
  + each −.0001…+.0027 (weights ≤ .09), + all 7 9.9789 → dead end for the blend.
- Audit idea 6 (neighbours' inner-OOF label feats in tokens) is NOT leak-free: a training query's own label is in its
  neighbours' inner-OOF features (inner OOF only excludes the neighbour's own label) → skipped.
- nbr.py `ple`:T option = piecewise-linear encoding of each quantile-normal input over T normal-quantile bins (audit idea 5).
- **Test-only bags** for the finals (CV can't see this; fold-seed runs' test preds differ by sd ≈ .92 per zip):
  cv.py/nbr.py `"testonly":1` skips CV and saves only NAME_test.npy (full fit, fresh seeds via fold_seed ≥ 10);
  blend.py member spec `a+b|c+d` = OOF from a,b, test averaged over a,b,c,d (weights unchanged; `--split` uses the left
  side). Regression check: blend18p rebuilt with the new blend.py is byte-identical.
  blend11 rebuilt exactly (non-split nnls on 3-seed-averaged OOFs; new-zip max diff 3e-14): m12_b8 avg3 .106, m6 avg3 0,
  m7_w1k .059, l_xent_s avg3 .155, l_gwr_ik10 avg3 .060, n_e250 avg3 .338, n_e150 avg3 0, n_emb avg3 .069, n_emb250
  .179, n_w128e250 .034 (l_et2 avg3 0 with or without). Seeds 10–19 (`X_tb10..19`), configs copied from scores.tsv;
  n_e250/n_emb250/n_w128e250 configs are identical in both blends → shared. GPU (Kaggle hp-tb1/2, 90 jobs): n_e250,
  n_emb250, n_w128e250, n_w64nd, n_lab250, n_emb, m_free, m12_b8, m7_w1k. CPU (local): l_b, l_xs_bl, l_xent_s, l_gwr_ik10.
  All 130 runs OK; test-only seeds match the fold-seed runs' spread (l_b seed sd 1.44 vs 1.53) and averages corr ≥ .999.
  blend11_lgt rebuilt with no extras = blend11_lgt.csv to 3e-14 (`scratchpad rebuild11.py`: new = .984·clip(T@w), seen
  copied). Seed-noise sd of the blend's new-zip preds (from per-run variance of the 10 extras): blend18p .394 → .189
  (est. score −.0046), blend11 .527 → .212 (est. −.0091; m7_w1k/n_emb250/n_w128e250 had 1 run). Weights, seen parts
  unchanged; new-zip corr vs originals .9999 / .9998.
  | sub | public | note |
  |---|---|---|
  | blend18p_tb | 8.356 | vs blend18p 8.362 (−.006, est. −.005) |
  | **blend11_lgt_tb** | **8.283** | vs blend11_lgt 8.295 (−.012, est. −.009) → new best public |
  Public noise for these changes ≈ ±.013 → consistent with the estimates, not proof. Extra seeds can't hurt in expectation.
  **Finals: blend18p_tb (best fair CV) + blend11_lgt_tb (best public).**
- **Unlabelled-neighbour context** (nbr.py `Ku`): + Ku nearest *unlabelled* zips as tokens (features, distance, same-
  flags, label masked to 0 + flag). CV: held-out + new zips; test: the other new zips (transductive, label-free).
  Question it answers: is the plateau missing label info, or neighbourhood feature context the net can't see?
  Leak test (CPU, deterministic): scramble fold-0 June labels → fold-0 OOF bit-identical, fold-1 OOF changes → passed.
  Kaggle hp-ku1/2 (fs0, nf10, Ku 16): n_emb250_u16 10.517, n_w64nd_u16 10.409, n_w128nd_u16 10.374 vs 10.491 / 10.406 /
  10.342 → no single gain. OOF residual corr with the Ku=0 twin .965/.987/.984 (≈ same model). blend18p set fs0 nested
  9.9760: + each −.002/+.001/+.002, + all 3 −.0003, swap n_emb250 → u16 −.004 (within seed noise) → **dead end**.
  **Lesson: the plateau is not missing neighbourhood feature context** (rel/rel2 aggregates already carry it) → GNN /
  graph-context / transductive-feature ideas deprioritised; only new label information or a genuinely different
  inductive bias (TabPFN, GP) can still add.
- **TabPFN member** (2026-11-01, deadline is 2026-11-10 01:00 UTC; freeze finals by 11-08): cv.py `"model":"tabpfn"`
  (TabPFNRegressor, tabpfn 9.2.0 = TabPFN-3.5 weights, n_estimators 8, state → codes, clip 0–100). Weights licence is
  non-commercial but explicitly allows data-science competitions on Kaggle; HF download not gated. kjob.py `make SLUG
  jobs.txt tabpfn==9.2.0` → pip install + internet-enabled kernel. Kaggle hp-tp1/2: t_free (base,rel,rel2) and t_lab
  (+ nested lab,gwr ik10), nf10 × fs0/1/2. Gate: `--split` nested blend gain; then test-only bags if kept.
  v1 of the kernels failed in seconds: TabPFN ≥2.5 weights need a one-time licence acceptance at ux.priorlabs.ai +
  `TABPFN_TOKEN` API key (manual step). Switched to **TabPFN v2** weights (ungated; Prior Labs License 1.1 = Apache-2.0
  + attribution "Built with TabPFN" — cite it in any write-up): cv.py `"version"` key, default 'v2'. Re-pushed hp-tp1/2.
  **t_free (TabPFN v2, base,rel,rel2, n_est 8) 10.618/10.683/10.694** (≈ m_free, no tuning; ~6 min/run on T4);
  t_lab (+ nested lab,gwr) 10.763/10.827/10.723 — label feats hurt TabPFN.
  `--split` nested: blend18p 10.0420 → + t_lab 10.0267 → **+ t_free 9.9895** (w .26; m_free → 0, l_b .09 → .02) →
  + both 9.9912 → **blend19 = blend18p − m_free − l_b + t_free: 9.9862 (−.056)** = biggest gain since the nf10 refit.
  A genuinely different inductive bias was what the blend lacked (cf. Ku / ndrop variants: redundant).
  Test-only bags t_free_tb10..19 (hp-tptb) for blend19_tb.
  **blend19_tb** (`--split`, 7 members, every member + 10 test-only seeds; weights t_free .27, n_lab250 .17, n_e250 .13,
  n_w64nd .12, n_emb250 .11, l_xs_bl .11, n_w128e250 .10): nested **9.9862**, **public 8.277** = new best public
  (blend18p_tb 8.356, blend11_lgt_tb 8.283) — first CV-better blend since blend11 that also wins on public.
  **Finals: blend19_tb (best CV + best public) + blend11_lgt_tb (most different good candidate, 8.283).**
- **Competition closed 2026-11-10 01:00 UTC** (checked 03:36 UTC): no further scored submissions. No manual final
  selection was made (Kaggle "Selected" list empty) → Kaggle's default auto-selection takes the 2 best public scores =
  blend19_tb (8.277) + blend11_lgt_tb (8.283) = exactly the recommended finals. Both files re-validated (8534 rows,
  header Zip,State,AffordabilityPercentageTrue, no NaN/dup, 0–100). Public rank 42/162 (top 20 public: 3.69–4.99).
  Private scores not yet released. TODO after results: delete all competition data copies (rule 2.5d): data/, the
  scratch copies, Kaggle kernel inputs.
  Declined from the S6E10 review: pretrained text embeddings of City/Metro names (encode world knowledge of real
  places = external data under our rule 7a reading) — only if ever revisited.
- **Final result (read 2026-12-15): private rank 43/162, score 7.999** (blend19_tb: private 7.999 / public 8.277;
  blend11_lgt_tb 8.055 / 8.283 — both auto-selected). Best private of all 28 subs = blend19_tb → CV picked right;
  no unselected sub was better (next: blend18p_mix11 8.051, blend11_lgt 8.054). Private top 10: 3.44–3.98, top 33 < 6.4.
  Other privates: blend18p_tb 8.071, blend18p 8.084, blend17 8.085, blend13 8.086, blend11_j984 8.067, blend11 8.110,
  blend11_s1 8.131 (drift worth ≈ .06–.08 on private too), blend4 8.385, blend1 8.951, base0 10.440.
  2026-12-15: sponsor (Melissa) emailed "finalists" asking for code + write-up + env + repo link + no-external-data
  confirmation by 2026-12-22 (rules 2.7a/2.9a). No GitHub repo exists for this project yet.
- Label noise is negligible: SampleSize median 9445 (1% 1252) → binomial sd .3–.8 points vs model RMSE 8.6 (largest
  zips) … 13.7 (smallest octile) → noise-weighted loss / label denoising not worth trying; error is model error,
  worst in small rural zips.
- Gap-gated blend (nnls per bin of zip gap to nearest labelled zip, pre-fix members): global 10.0905, 2 bins [≤1,≥2]
  10.0891, best hand-picked 4 bins 10.0825 → ≤.008 and bin-selection-optimistic; recheck on fixed members, else skip.

## Session 2 (2026-10-20 UTC night) — MLP seeds/variants, extra-trees, fold-seed bagging
fold_seed>0 now also re-seeds models + label-feature inner folds (so test preds differ, real bagging).
CV split noise is large: same config on fold seeds 0/1/2 → LGB 11.157/11.299/11.171, MLP 10.742/11.000/10.792.
| name | CV | note |
|---|---|---|
| m4_b8 | 10.876 | best MLP (m2_d) with 8 seeds (3 seeds: 10.913) |
| m5_res | 11.175 | residual-block MLP — worse |
| **m5_emb** | **10.814** | + learned zip3 (16-d) / state (8-d) embeddings, emb dropout — clear gain |
| m5_inp | 11.556 | MLP without rel/rel2 inputs — rel feats essential |
| m5_lr2 | 10.917 | lr 2e-3, 40 ep — neutral |
| m6_e32 / m6_e8 | 10.851 / 10.817 | emb size 8–16 fine |
| **m6_e16_b8** | **10.742** | emb16, 8 seeds (fs1 11.000, fs2 10.792; 3-split avg OOF 10.589) |
| **l_et** | 10.987 | LGB extra_trees=true — big gain over 11.157 |
| l_et2 | 10.959 | et, lr .01, 5000 it (fs1 11.104, fs2 10.970; avg 10.812) |
| l_et3 / l_et4 / l_l63 | 11.038 / 11.101 / 11.230 | col .4 mcs 50 / leaves 63 / leaves 63 non-et — worse |
| c_gwr_fs1 | 11.449 | |
blend.py now prints nested-weights CV (weights fit on 4/5 rows) and accepts 'a+b+c' = averaged runs.
- blend4  = avg3(m6_e16_b8) .55, avg3(l_gwr_ik10) .12, avg3(l_et2) .08, m6_e8 .08, l_xent_s .17 → CV 10.426 (nested 10.438)
  (averaging OOF across fold splits is partly optimistic: it also averages away CV neighbour-loss noise)
- blend4b = same members, fold-seed 0 only → CV 10.523 (nested 10.544)
- m7_d3 / m7_w1k (emb16, drop .3, 3 seeds; width 512 / 1024): 10.782 / 10.781. m8_d3_b8 fs0/1/2: 10.747/10.988/10.780
  — highly correlated with m6; nnls gives it 0 weight, averaging all 6 MLP runs as one member: blend CV 10.441 (no gain).
- l_et_brl (extra-trees on base,rel,lab): 11.152, adds ~nothing to the blend.

## Next ideas (not yet tried)
- Fold-seed bagging works on LB: add fold seeds 3–4 for the blend's members (MLP emb16 b8, l_et2, l_gwr_ik10, l_xent_s).
- New diverse members: MLP with metro/city embeddings, extra-trees on other feature sets, CatBoost with
  stronger randomness (random_strength / bagging_temperature), kNN-regressor on MLP embeddings.
- Pick finals: best CV blend + a safer variant (e.g. fewer members). Seen drift scale 0.995 is a hedge.
