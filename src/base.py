"""Baseline. New zips: LGBM on July features -> June target (validation = held-out zips, July features).
Seen zips: June value (persistence). Usage: python base.py [OUT]  -> subs/OUT.csv"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from common import load, zip_folds, rmse, Y, NUM, ROOT

may, jun, jul = load()
cats = pd.concat([jun.State, jul.State]).astype('category').cat.categories


def feats(d):
    X = d[NUM].copy()
    X['zip'] = d.index.astype(int)
    X['state'] = pd.Categorical(d.State, categories=cats)
    X['r2i'] = d.RentIndex * 12 / d.AnnualMedianHouseholdIncome
    return X


P = dict(objective='regression', learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_estimators=1500)
zips = jun.index
fold = zip_folds(zips)
X, y = feats(jul.loc[zips]), jun[Y].values  # July features paired with June target
oof = np.zeros(len(zips))
for f in range(5):
    m = lgb.LGBMRegressor(**P).fit(X[fold != f], y[fold != f])
    oof[fold == f] = m.predict(X[fold == f])
print(f'new-zip CV RMSE {rmse(oof, y):.4f}')

if len(sys.argv) > 1:
    new = jul.index[~jul.seen]
    pred = pd.Series(jun[Y], index=jul.index)  # seen: persistence
    pred[new] = lgb.LGBMRegressor(**P).fit(X, y).predict(feats(jul.loc[new]))
    sub = pd.read_csv(ROOT / 'data/sample_submission.csv', dtype={'Zip': str})
    sub[Y] = pred.loc[sub.Zip].clip(0, 100).values
    assert sub[Y].notna().all() and len(sub) == len(jul)
    (ROOT / 'subs').mkdir(exist_ok=True)
    sub.to_csv(ROOT / f'subs/{sys.argv[1]}.csv', index=False)
    print('wrote', sys.argv[1])
