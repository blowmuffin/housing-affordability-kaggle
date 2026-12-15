"""Neighbour-attention model. python nbr.py NAME '{"json params"}'
Each query zip attends over its K nearest labelled zips (by zip number, never itself): every neighbour token carries
the neighbour's features, its June target, zip distance and same-zip3/metro/city/state flags. Attention weights and
values are learned from (query, neighbour) pairs, so the model decides how much each neighbour's label transfers.
Inputs are label-free July features (base, rel, rel2). Train = seen zips; queries in the training fold use the training
fold minus themselves as neighbours, held-out zips use the training fold (same density, no nested folds needed).
Writes oof/NAME_{oof,test}.npy + oof/scores.tsv like cv.py, so blend.py works unchanged."""
import sys, json, time, numpy as np, pandas as pd, torch
from sklearn.preprocessing import QuantileTransformer
from common import load, zip_folds, rmse, Y, ROOT
import feats as F

name = sys.argv[1]
H = dict(K=32, width=256, drop=0.2, lr=1e-3, wd=0.05, epochs=60, bs=256, bags=3, fold_seed=0, ymean=0, emb=0, heads=1, Kf=0,
         lab='', ik=10, ndrop=0, nf=5, ple=0, testonly=0, Ku=0) | \
    (json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
t0 = time.time()

may, jun, jul = load()
states = jul.State.astype('category').cat.categories
X = pd.concat([F.base(jul, states).drop(columns='state'), F.rel(jul, jul), F.rel2(jul, jul)], axis=1).astype(float)
nanc = [c for c in X if X[c].isna().any()]
X = pd.concat([X.fillna(X.median()), X[nanc].isna().astype(float).add_suffix('_na')], axis=1)
Xq = QuantileTransformer(n_quantiles=200, output_distribution='normal', random_state=0).fit_transform(X)  # label-free
if H['ple']:  # piecewise-linear encoding (Gorishniy et al. 2022): each feature -> ple bins over normal quantiles
    from scipy.stats import norm
    assert not H['Kf'], 'Kf reads raw Xq columns'
    e = norm.ppf(np.linspace(.002, .998, H['ple'] + 1))
    Xq = np.clip((Xq[..., None] - e[:-1]) / np.diff(e), 0, 1).reshape(len(Xq), -1)
kz = F.keys(jul)
KEYS = np.stack([pd.factorize(kz[k])[0] for k in ('zip3', 'metro', 'city', 'state')], 1)
zint = jul.index.astype(int).values
pos = pd.Series(np.arange(len(jul)), index=jul.index)
ptr, pnew = pos[jun.index].values, pos[jul.index[~jul.seen]].values  # rows of train zips / new zips in `jul`
yall = np.full(len(jul), np.nan); yall[ptr] = jun[Y].values
ynb = yall.copy(); ynb[ptr] = (jun[Y].values + may[Y].values) / 2 if H['ymean'] else jun[Y].values  # label shown for neighbours

G = dict(x=torch.tensor(Xq, dtype=torch.float32, device=dev), k=torch.tensor(KEYS, device=dev),
         y=torch.tensor(np.nan_to_num(yall) / 100, dtype=torch.float32, device=dev),
         yn=torch.tensor(np.nan_to_num(ynb) / 100, dtype=torch.float32, device=dev))


def nbrs(q, r, K):
    """K nearest rows of r (by zip number) for each row of q, excluding the query row itself. Returns (idx, dist)."""
    o = r[np.argsort(zint[r])]; zr = zint[o]
    pad = np.full(K + 1, 10 ** 9)
    zp = np.r_[-pad, zr, pad]; op = np.r_[np.full(K + 1, -1), o, np.full(K + 1, -1)]
    win = np.searchsorted(zr, zint[q])[:, None] + np.arange(2 * K + 2)[None, :]  # original pos-K-1 .. pos+K
    dist = np.abs(zp[win] - zint[q][:, None]).astype(float)
    dist[op[win] == q[:, None]] = np.inf  # never attend to yourself
    srt = np.argsort(dist, 1, kind='stable')[:, :K]
    idx, d = np.take_along_axis(op[win], srt, 1), np.take_along_axis(dist, srt, 1)
    if H['Kf']:  # + Kf most feature-similar zips of r in the same state (raw features, state one-hot penalty)
        from sklearn.neighbors import NearestNeighbors
        Z = np.c_[Xq[:, :14], pd.get_dummies(jul.State).values * 3.0]
        fi = r[NearestNeighbors(n_neighbors=H['Kf'] + 1).fit(Z[r]).kneighbors(Z[q])[1]]
        fi = np.array([row[row != qq][:H['Kf']] for row, qq in zip(fi, q)])
        idx, d = np.c_[idx, fi], np.c_[d, np.abs(zint[fi] - zint[q][:, None])]
    assert (idx >= 0).all() and not (idx == q[:, None]).any() and np.isin(idx, r).all()
    return idx, d


class Net(torch.nn.Module):
    def __init__(s, p, W, drop, codes=None):
        super().__init__()
        nn = torch.nn
        E = H['emb']  # optional zip3/metro/state embeddings of the query (codes unseen in training -> 0)
        if E:
            s.codes = codes
            s.emb = nn.ModuleList(nn.Embedding(int(codes[:, i].max()) + 1, d) for i, d in enumerate((E, E, E // 2)))
            s.edrop = nn.Dropout(drop)
        s.enc = nn.Sequential(nn.Linear(p, W), nn.SiLU(), nn.Dropout(drop), nn.Linear(W, W), nn.SiLU())
        s.pair = nn.Sequential(nn.Linear(3 * W + 6 + bool(H['Ku']), W), nn.SiLU(), nn.Dropout(drop), nn.Linear(W, W + H['heads']))
        s.W, s.h = W, H['heads']
        nl = G['l'].shape[1] if 'l' in G else 0  # optional query label features (lab/gwr, nested out-of-fold)
        if nl: s.lenc = nn.Sequential(nn.Linear(nl, W), nn.SiLU(), nn.Dropout(drop))
        s.out = nn.Sequential(nn.Linear(2 * W + (2 * E + E // 2 if E else 0) + (W if nl else 0), W), nn.SiLU(), nn.Dropout(drop), nn.Linear(W, 1))

    def forward(s, q, nb, ld):
        hq = s.enc(G['x'][q]); hn = s.enc(G['x'][nb])  # (B,W), (B,K,W)
        same = (G['k'][nb] == G['k'][q][:, None, :]).float()  # (B,K,4)
        lm = G['lm'][nb]  # 1 = labelled neighbour (training rows); 0 = feature-only context zip (Ku), label masked
        tok = torch.cat([hq[:, None].expand_as(hn), hn, hq[:, None] - hn, (G['yn'][nb] * lm)[..., None], ld[..., None], same]
                        + ([lm[..., None]] if H['Ku'] else []), -1)
        sv = s.pair(tok)
        lg = sv[..., :s.h]
        if s.training and H['ndrop']: lg = lg.masked_fill(torch.rand(lg.shape[:2] + (1,), device=lg.device) < H['ndrop'], -1e9)
        w = torch.softmax(lg, 1)  # (B,K,heads): each head pools its own W/heads slice of the values
        pooled = (w[..., None] * sv[..., s.h:].reshape(*sv.shape[:2], s.h, s.W // s.h)).sum(1).reshape(len(q), s.W)
        z = [hq, pooled]
        if H['emb']: z.append(s.edrop(torch.cat([e(s.codes[q, i]) for i, e in enumerate(s.emb)], 1)))
        if hasattr(s, 'lenc'): z.append(s.lenc(G['l'][q]))
        return s.out(torch.cat(z, 1))[:, 0]


def fit_pred(tr, te, seed):
    """train on rows tr (neighbours: tr minus self), predict rows te (neighbours: tr)."""
    torch.manual_seed(seed); np.random.seed(seed)
    ntr, dtr = nbrs(tr, tr, H['K']); nte, dte = nbrs(te, tr, H['K'])
    if H['Ku']:  # + Ku nearest unlabelled zips (features only): in CV held-out + new zips, at test the other new zips
        un = np.setdiff1d(np.arange(len(jul)), tr)
        (a, da), (b, db) = nbrs(tr, un, H['Ku']), nbrs(te, un, H['Ku'])
        ntr, dtr, nte, dte = np.c_[ntr, a], np.c_[dtr, da], np.c_[nte, b], np.c_[dte, db]
    T = lambda a, f=torch.long: torch.tensor(a, dtype=f, device=dev)
    G['lm'] = T(np.isin(np.arange(len(jul)), tr), torch.float32)
    qtr, ntr, ltr = T(tr), T(ntr), T(np.log1p(dtr), torch.float32)
    qte, nte, lte = T(te), T(nte), T(np.log1p(dte), torch.float32)
    codes = None
    if H['emb']:  # zip3 / metro / state ids seen among training rows -> 1..n, everything else -> 0
        codes = np.zeros((len(jul), 3), int)
        for i, c in enumerate((0, 1, 3)):
            m = np.zeros(KEYS[:, c].max() + 1, int); seen = np.unique(KEYS[tr, c]); m[seen] = np.arange(1, len(seen) + 1)
            codes[:, i] = m[KEYS[:, c]]
        codes = T(codes)
    net = Net(Xq.shape[1], H['width'], H['drop'], codes).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=H['lr'], weight_decay=H['wd'])
    nb = (len(tr) + H['bs'] - 1) // H['bs']
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=H['lr'], total_steps=H['epochs'] * nb)
    for _ in range(H['epochs']):
        net.train()
        for b in torch.randperm(len(tr), device=dev).tensor_split(nb):  # equal-size batches (see cv.py mlp)
            loss = ((torch.sigmoid(net(qtr[b], ntr[b], ltr[b])) - G['y'][qtr[b]]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        return 100 * torch.cat([torch.sigmoid(net(qte[b], nte[b], lte[b])) for b in torch.arange(len(te), device=dev).split(1024)]).cpu().numpy()


def bagged(tr, te):
    if H['lab']:  # label feats: training rows nested out-of-fold (ik inner folds), predicted rows from all of tr
        fams = H['lab'].split(',')
        A = F.oof_label_feats(jul.iloc[tr], yall[tr], k=H['ik'], seed=1 + H['fold_seed'], fams=fams)
        B = F.label_feats(jul.iloc[te], jul.iloc[tr], yall[tr], fams=fams)
        med = A.median(); qt = QuantileTransformer(n_quantiles=200, output_distribution='normal', random_state=0).fit(A.fillna(med))
        L = np.zeros((len(jul), A.shape[1])); L[tr] = qt.transform(A.fillna(med)); L[te] = qt.transform(B.fillna(med))
        G['l'] = torch.tensor(L, dtype=torch.float32, device=dev)
    return np.mean([fit_pred(tr, te, b + 100 * H['fold_seed']) for b in range(H['bags'])], 0)


y = jun[Y].values
fold = zip_folds(jun.index, k=H['nf'], seed=H['fold_seed'])
oof = np.zeros(len(y))
for f in range(0 if H['testonly'] else H['nf']):  # testonly: extra full-fit seeds, test pred only (blend.py 'a|a_tb')
    oof[fold == f] = bagged(ptr[fold != f], ptr[fold == f])
score = rmse(oof, y)
fs = [rmse(oof[fold == f], y[fold == f]) for f in range(H['nf'])]
test = bagged(ptr, pnew)
np.save(ROOT / f'oof/{name}_test.npy', test)
if H['testonly']: sys.exit(print(name, 'test-only', f'{time.time() - t0:.0f}s'))
np.save(ROOT / f'oof/{name}_oof.npy', oof)
line = f'{name}\t{score:.4f}\t{" ".join(f"{s:.3f}" for s in fs)}\tnbr\tnbr {json.dumps(H)}\t{Xq.shape[1]}f\t{time.time() - t0:.0f}s'
open(ROOT / 'oof/scores.tsv', 'a', encoding='utf-8').write(line + '\n')
print(line)
