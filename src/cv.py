"""New-zip model CV. python cv.py NAME fam1,fam2 '{"json params"}'
fams: base (raw July feats), rel (label-free relative-to-area feats), lab (neighbour/area target feats).
JSON keys popped first: model (lgb|xgb|cat), fold_seed; the rest override that model's defaults.
Train rows = seen zips with July features -> June target. Held-out folds mimic new zips.
Writes oof/NAME_oof.npy (per seen zip), oof/NAME_test.npy (per new zip), appends oof/scores.tsv."""
import sys, json, time, numpy as np, pandas as pd, lightgbm as lgb
from common import load, zip_folds, rmse, Y, ROOT
import feats as F

name, fams = sys.argv[1], sys.argv[2].split(',')
P = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
seed = P.pop('fold_seed', 0)
MODEL = P.pop('model', 'lgb')
IK = P.pop('ik', 5)  # inner folds for the training rows' label features
BAGS = P.pop('bags', 1)  # model seeds averaged
TGT = P.pop('tgt', 'jun')  # jun | mean (avg of May & June target)
NF = P.pop('nf', 5)  # outer folds (more folds = training-label density closer to test)
TESTONLY = P.pop('testonly', 0)  # skip CV: extra full-fit seeds for the test prediction only (blend.py 'a|a_tb')
if MODEL == 'lgb':
    P = dict(objective='regression', learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_estimators=1500) | P

may, jun, jul = load()
states = jul.State.astype('category').cat.categories
zips, new = jun.index, jul.index[~jul.seen]
T, N = jul.loc[zips], jul.loc[new]  # July features: train zips / new zips
y = jun[Y].values if TGT == 'jun' else (jun[Y].values + may[Y].values) / 2
LAB = [f for f in fams if f in ('lab', 'fknn', 'gwr', 'gwr2')]


def free(d):
    parts = []
    if 'base' in fams: parts.append(F.base(d, states))
    if 'rel' in fams: parts.append(F.rel(d, jul))
    if 'rel2' in fams: parts.append(F.rel2(d, jul))
    if 'cats' in fams:  # raw high-cardinality keys, for CatBoost's ordered target statistics only
        parts.append(pd.DataFrame({'metro': d.Metro.fillna('NA'), 'city': d.City.fillna('NA') + '|' + d.State, 'zip3': d.index.str[:3]}, index=d.index))
    return pd.concat(parts, axis=1)


def fit_pred(Xtr, ytr, Xte):
    # fold_seed>0 also re-seeds the models (and the label-feature inner folds below), so its TEST preds differ too
    global P
    if BAGS > 1 or seed:
        base, out = dict(P), 0
        for b in range(BAGS):
            P = base | {'random_state': b + 100 * seed}
            out = out + fit1(Xtr, ytr, Xte) / BAGS
        P = base
        return out
    return fit1(Xtr, ytr, Xte)


def mlp(Xtr, ytr, Xte):
    """MLP on quantile-normalised features (+NaN flags, one-hot state); sigmoid*100 output, MSE loss."""
    import torch
    from sklearn.preprocessing import QuantileTransformer
    H = dict(width=256, depth=3, drop=0.1, lr=1e-3, wd=1e-4, epochs=60, bs=256, arch='mlp', emb=0, embm=0, embc=0) | \
        {k: v for k, v in P.items() if k != 'random_state'}
    # optional learned embeddings of zip3 / state (vocab from training rows, unseen -> 0)
    def codes(col, vocab=None):
        vocab = vocab if vocab is not None else {v: i + 1 for i, v in enumerate(pd.unique(col))}
        return np.array([vocab.get(v, 0) for v in col]), vocab
    z3a, v3 = codes((Xtr.zip // 100).values); z3b, _ = codes((Xte.zip // 100).values, v3)
    sta, vs = codes(Xtr.state.astype(str).values); stb, _ = codes(Xte.state.astype(str).values, vs)
    mt = jul.Metro.fillna('NA')  # metro embedding (embm>0)
    mta, vm = codes(mt.reindex(Xtr.index).values); mtb, _ = codes(mt.reindex(Xte.index).values, vm)
    ct = jul.City.fillna('NA') + '|' + jul.State  # city embedding (embc>0)
    cta, vc = codes(ct.reindex(Xtr.index).values); ctb, _ = codes(ct.reindex(Xte.index).values, vc)
    def prep(X):
        X = X.copy()
        if 'state' in X: X = pd.concat([X.drop(columns='state'), pd.get_dummies(X.state, prefix='st').astype(float)], axis=1)
        return X.astype(float)
    A, B = prep(Xtr), prep(Xte)
    nanc = [c for c in A if A[c].isna().any() or B[c].isna().any()]
    med = A.median()
    A = pd.concat([A.fillna(med), A[nanc].isna().astype(float).add_suffix('_na')], axis=1)
    B = pd.concat([B.fillna(med), B[nanc].isna().astype(float).add_suffix('_na')], axis=1)
    qt = QuantileTransformer(n_quantiles=200, output_distribution='normal', random_state=0).fit(A)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    a = torch.tensor(qt.transform(A), dtype=torch.float32, device=dev); b = torch.tensor(qt.transform(B), dtype=torch.float32, device=dev)
    t = torch.tensor(np.asarray(ytr) / 100, dtype=torch.float32, device=dev)
    ca = torch.tensor(np.c_[z3a, sta, mta, cta], device=dev); cb = torch.tensor(np.c_[z3b, stb, mtb, ctb], device=dev)
    torch.manual_seed(P.get('random_state', 0))
    nn, W, E = torch.nn, H['width'], H['emb']

    class Net(nn.Module):
        def __init__(s, d):
            super().__init__()
            if E:
                s.e3, s.es, s.ed = nn.Embedding(len(v3) + 1, E), nn.Embedding(len(vs) + 1, E // 2), nn.Dropout(H['drop'])
                d += E + E // 2
            if H['embm']:
                s.em, s.emd = nn.Embedding(len(vm) + 1, H['embm']), nn.Dropout(H['drop'])
                d += H['embm']
            if H['embc']:
                s.ec, s.ecd = nn.Embedding(len(vc) + 1, H['embc']), nn.Dropout(H['drop'])
                d += H['embc']
            if H['arch'] == 'res':
                s.inp = nn.Linear(d, W)
                s.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(W), nn.Linear(W, W), nn.SiLU(), nn.Dropout(H['drop']),
                                                       nn.Linear(W, W)) for _ in range(H['depth']))
                s.out = nn.Sequential(nn.LayerNorm(W), nn.SiLU(), nn.Linear(W, 1))
            else:
                L = []
                for _ in range(H['depth']):
                    L += [nn.Linear(d, W), nn.SiLU(), nn.Dropout(H['drop'])]; d = W
                s.body = nn.Sequential(*L, nn.Linear(d, 1))

        def forward(s, x, c):
            if E: x = torch.cat([x, s.ed(torch.cat([s.e3(c[:, 0]), s.es(c[:, 1])], 1))], 1)
            if H['embm']: x = torch.cat([x, s.emd(s.em(c[:, 2]))], 1)
            if H['embc']: x = torch.cat([x, s.ecd(s.ec(c[:, 3]))], 1)
            if H['arch'] != 'res': return s.body(x)[:, 0]
            h = s.inp(x)
            for blk in s.blocks: h = h + blk(h)
            return s.out(h)[:, 0]

    net = Net(a.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=H['lr'], weight_decay=H['wd'])
    nb = (len(a) + H['bs'] - 1) // H['bs']
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=H['lr'], total_steps=H['epochs'] * nb)
    for ep in range(H['epochs']):
        net.train()
        # equal-size batches: at nf 10 a 3-row tail batch (6147 % 256) made a noisy full step every epoch (+.3 RMSE)
        for idx in torch.randperm(len(a), device=dev).tensor_split(nb):
            loss = ((torch.sigmoid(net(a[idx], ca[idx])) - t[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        return 100 * torch.sigmoid(net(b, cb)).cpu().numpy()


def fit1(Xtr, ytr, Xte):
    if MODEL == 'mlp':
        return mlp(Xtr, ytr, Xte)
    if MODEL == 'tabpfn':  # pretrained TabPFN; v2 weights = Apache-2.0 + attribution, ungated ('v3.5' needs TABPFN_TOKEN)
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        num = lambda d: d.assign(state=d.state.cat.codes) if 'state' in d else d
        m = TabPFNRegressor.create_default_for_version(ModelVersion(P.get('version', 'v2')), n_estimators=P.get('n_estimators', 8),
                                                       random_state=P.get('random_state', 0))
        return np.clip(m.fit(num(Xtr), ytr).predict(num(Xte)), 0, 100)
    if MODEL == 'cat':
        from catboost import CatBoostRegressor, CatBoostClassifier
        c = [k for k in ('state', 'metro', 'city', 'zip3') if k in Xtr]
        prm = dict(iterations=1500, learning_rate=0.06, depth=6, verbose=0, cat_features=c) | P
        if prm.get('loss_function') == 'CrossEntropy':  # soft labels in [0,1]
            return 100 * CatBoostClassifier(**prm).fit(Xtr, ytr / 100).predict_proba(Xte)[:, 1]
        return CatBoostRegressor(**prm).fit(Xtr, ytr).predict(Xte)
    if MODEL == 'xgb':
        import xgboost as xgb
        prm = dict(n_estimators=1500, learning_rate=0.02, max_depth=6, subsample=0.8, colsample_bytree=0.6,
                   min_child_weight=5, enable_categorical=True, tree_method='hist') | P
        if prm.get('objective') == 'reg:logistic':
            return 100 * xgb.XGBRegressor(**prm).fit(Xtr, ytr / 100).predict(Xte)
        return xgb.XGBRegressor(**prm).fit(Xtr, ytr).predict(Xte)
    if P.get('objective') == 'cross_entropy':  # bounded target: fit share in [0,1]
        return 100 * lgb.LGBMRegressor(**P).fit(Xtr, ytr / 100).predict(Xte)
    return lgb.LGBMRegressor(**P).fit(Xtr, ytr).predict(Xte)


t0 = time.time()
XT, XN = free(T), free(N)
fold = zip_folds(zips, k=NF, seed=seed)
oof = np.zeros(len(zips))
for f in range(0 if TESTONLY else NF):
    tr, va = fold != f, fold == f
    Xtr, Xva = XT[tr], XT[va]
    if LAB:
        Xtr = pd.concat([Xtr, F.oof_label_feats(T[tr], y[tr], k=IK, seed=1 + seed, fams=LAB)], axis=1)
        Xva = pd.concat([Xva, F.label_feats(T[va], T[tr], y[tr], fams=LAB)], axis=1)
    oof[va] = fit_pred(Xtr, y[tr], Xva)
yj = jun[Y].values  # always score against the June target
score = rmse(oof, yj)
fs = [rmse(oof[fold == f], yj[fold == f]) for f in range(NF)]
if LAB:
    XT = pd.concat([XT, F.oof_label_feats(T, y, k=IK, seed=1 + seed, fams=LAB)], axis=1)
    XN = pd.concat([XN, F.label_feats(N, T, y, fams=LAB)], axis=1)
test = fit_pred(XT, y, XN)
(ROOT / 'oof').mkdir(exist_ok=True)
np.save(ROOT / f'oof/{name}_test.npy', test)
if TESTONLY: sys.exit(print(name, 'test-only', f'{time.time() - t0:.0f}s'))
np.save(ROOT / f'oof/{name}_oof.npy', oof)
line = f'{name}\t{score:.4f}\t{" ".join(f"{s:.3f}" for s in fs)}\t{sys.argv[2]}\t{MODEL} tgt={TGT} ik={IK} bags={BAGS} fs={seed} {json.dumps(P)}\t{XT.shape[1]}f\t{time.time() - t0:.0f}s'
open(ROOT / 'oof/scores.tsv', 'a', encoding='utf-8').write(line + '\n')
print(line)
