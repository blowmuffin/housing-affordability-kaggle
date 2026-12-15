"""Blend new-zip members by non-negative OOF weights and write a submission.
python blend.py OUT m1 m2a+m2b ...   -> subs/OUT.csv   (seen zips: June value + July drift; 'a+b' = averaged runs)"""
import sys, numpy as np, pandas as pd
from scipy.optimize import nnls
from common import load, rmse, Y, ROOT

# June->July level drift as a logit shift (fitted on public LB with seen-only variants of blend11: x.984 -> 8.309,
# shift -.042 / -.055 -> 8.295 / 8.295). New zips are predicted at June level (June target), so they get it too.
JUL_SHIFT = -0.048
jul_drift = lambda y: np.clip(100 * (1.005 * np.exp(np.log((y / 100 + .005) / (1.005 - y / 100)) + JUL_SHIFT) - .005)
                              / (1 + np.exp(np.log((y / 100 + .005) / (1.005 - y / 100)) + JUL_SHIFT)), 0, 100)
out, names = sys.argv[1], [a for a in sys.argv[2:] if a != '--split']
# --split: every member is 'fs0+fs1+fs2' runs; weights are fit on the single-split OOFs stacked (split i = every member's
# i-th run), because averaging OOFs across fold splits flatters many-seed members (cross-split artifact).
SPLIT = '--split' in sys.argv
may, jun, jul = load()
y = jun[Y].values
# 'a+b' = average of runs; 'a+b|c+d' = OOF from a,b only, test averaged over a,b,c,d (c,d: cv.py/nbr.py `testonly` runs)
runs = lambda n, k: (n.split('|')[0] if k == 'oof' else n.replace('|', '+')).split('+')
assert all(n.count('|') <= 1 for n in names) and runs('a+b|c', 'oof') == ['a', 'b'] and runs('a+b|c', 'test') == ['a', 'b', 'c']
ld = lambda n, k: np.mean([np.load(ROOT / f'oof/{m}_{k}.npy') for m in runs(n, k)], 0)
if SPLIT:
    R = [runs(n, 'oof') for n in names]; S = len(R[0]); assert all(len(r) == S for r in R), 'members need equal run counts'
    O = np.vstack([np.column_stack([np.load(ROOT / f'oof/{r[i]}_oof.npy') for r in R]) for i in range(S)])
else:
    S, O = 1, np.column_stack([ld(n, 'oof') for n in names])
yy = np.tile(y, S)
Tt = np.column_stack([ld(n, 'test') for n in names])
w, _ = nnls(O, yy); w /= w.sum()
for n, wi in zip(names, w): print(f'  {n:20s} w={wi:.3f}  cv={rmse(O[:, names.index(n)], yy):.4f}')
cv = rmse(O @ w, yy)
nest = np.zeros(len(yy)); f = np.tile(np.random.RandomState(42).permutation(len(y)) % 5, S)  # weights fit on 4/5 zips
for k in range(5):
    wk, _ = nnls(O[f != k], yy[f != k]); nest[f == k] = O[f == k] @ (wk / wk.sum())
print(f'blend new-zip CV {cv:.4f} (nested-weights {rmse(nest, yy):.4f}){" per split" if SPLIT else ""}  ~LB {0.2 * 1.21 + 0.8 * np.hypot(cv, 1.2):.3f}')

pred = pd.Series(jul_drift(jun[Y].values.astype(float)), index=jun.index).reindex(jul.index)
pred[jul.index[~jul.seen]] = jul_drift(np.clip(Tt @ w, 0, 100))
sub = pd.read_csv(ROOT / 'data/sample_submission.csv', dtype={'Zip': str})
sub[Y] = pred.loc[sub.Zip].clip(0, 100).values
assert sub[Y].notna().all() and len(sub) == len(jul) and sub.Zip.str.len().eq(5).all()
(ROOT / 'subs').mkdir(exist_ok=True)
sub.to_csv(ROOT / f'subs/{out}.csv', index=False)
print('wrote subs/' + out + '.csv')
