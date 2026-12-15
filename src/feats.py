"""Feature families. Rows = zips (July features). Label features are computed from a reference set of labelled zips
that never contains the row itself (see `label_feats` / `oof_label_feats`)."""
import numpy as np, pandas as pd
from common import NUM

KS = (1, 3, 5, 10, 20, 50)


def keys(d):
    return {'zip3': d.index.str[:3], 'zip2': d.index.str[:2], 'metro': d.Metro.fillna('NA').values,
            'city': (d.City.fillna('NA') + '|' + d.State).values, 'state': d.State.values}


def base(d, states):
    X = d[NUM].copy()
    X['zip'] = d.index.astype(int)
    X['state'] = pd.Categorical(d.State, categories=states)
    X['r2i'] = d.RentIndex * 12 / d.AnnualMedianHouseholdIncome
    return X


def rel(d, allx):
    """label-free: each feature relative to its zip3 / metro mean over ALL zips (train + test, July)."""
    out = {}
    ka = keys(allx)
    kd = keys(d)
    for g in ('zip3', 'metro'):
        m = allx[NUM].groupby(ka[g]).mean()
        gm = m.reindex(kd[g]).values
        for i, c in enumerate(NUM):
            out[f'{c}_d{g}'] = d[c].values - gm[:, i]
        out[f'n_{g}'] = pd.Series(ka[g]).value_counts().reindex(kd[g]).fillna(0).values
    return pd.DataFrame(out, index=d.index)


FK = ['RentIndex', 'AnnualMedianHouseholdIncome', 'OwnerPercent', 'MedianHomeLengthofResidence', 'AvgNumberofChildren',
      'AvgNumberofAdults', 'AvgHouseholdSize', 'AvgGenerationsinHousehold', 'YoungAdultinHouseholdPercent',
      'SeniorAdultinHouseholdPercent']


def fspace(d):
    X = d[FK].copy()
    X['RentIndex'] = np.log(X.RentIndex.fillna(X.RentIndex.groupby(d.State).transform('median')).fillna(X.RentIndex.median()))
    X['AnnualMedianHouseholdIncome'] = np.log(X.AnnualMedianHouseholdIncome)
    X['r2i'] = np.exp(X.RentIndex) * 12 / np.exp(X.AnnualMedianHouseholdIncome)
    return X


def fknn_feats(q, ref, yref):
    """target mean of the most similar zips in standardized feature space (global, and same-state-penalised)."""
    from sklearn.neighbors import NearestNeighbors
    A, B = fspace(ref), fspace(q)
    mu, sd = A.mean(), A.std()
    A, B = ((A - mu) / sd).values, ((B - mu) / sd).values
    yr, out = np.asarray(yref, float), {}
    st = pd.get_dummies(pd.concat([ref.State, q.State])).values.astype(float) * 3
    for tag, a, b in [('g', A, B), ('s', np.c_[A, st[:len(ref)]], np.c_[B, st[len(ref):]])]:
        dist, idx = NearestNeighbors(n_neighbors=50).fit(a).kneighbors(b)
        for k in (5, 20, 50):
            out[f'fk{tag}{k}'] = yr[idx[:, :k]].mean(1)
        out[f'fkd{tag}5'] = dist[:, 4]
    return pd.DataFrame(out, index=q.index)


def rel2(d, allx, k=10):
    """label-free: feature relative to city/state means and to the mean of the k nearest zips by number (all July zips,
    self excluded), plus a few ratios."""
    out = {}
    ka, kd = keys(allx), keys(d)
    for g in ('city', 'state'):
        gm = allx[NUM].groupby(ka[g]).mean().reindex(kd[g]).values
        for i, c in enumerate(NUM):
            out[f'{c}_d{g}'] = d[c].values - gm[:, i]
    za = allx.index.astype(int).values; o = np.argsort(za); za = za[o]; A = allx[NUM].values[o]
    zq = d.index.astype(int).values
    pad = np.full(k, 10 ** 9)
    zp = np.r_[-pad, za, pad]; Ap = np.r_[np.full((k, len(NUM)), np.nan), A, np.full((k, len(NUM)), np.nan)]
    win = np.searchsorted(za, zq)[:, None] + np.arange(2 * k + 1)[None, :]  # original pos-k .. pos+k
    dist = np.abs(zp[win] - zq[:, None]).astype(float); dist[dist == 0] = np.inf  # drop self
    nb = np.take_along_axis(win, np.argsort(dist, 1, kind='stable')[:, :k], 1)
    M = np.nanmean(Ap[nb], axis=1)
    for i, c in enumerate(NUM):
        out[f'{c}_dknn'] = d[c].values - M[:, i]
    out['kids_per_adult'] = d.AvgNumberofChildren / d.AvgNumberofAdults
    out['rent_per_person'] = d.RentIndex * 12 / (d.AnnualMedianHouseholdIncome / d.AvgHouseholdSize)
    out['senior_x_own'] = d.SeniorAdultinHouseholdPercent * d.OwnerPercent
    out['len_x_own'] = d.MedianHomeLengthofResidence * d.OwnerPercent
    return pd.DataFrame(out, index=d.index)


def gwr_feats(q, ref, yref, Ks=(30, 100), lam=3.0, tag='gwr'):
    """geographically weighted ridge: for each query, fit y ~ standardized features on its K nearest ref zips
    (by zip number, tricube-ish weights) and predict the query. Captures region-specific slopes."""
    A, B = fspace(ref), fspace(q)
    mu, sd = A.mean(), A.std()
    A = np.c_[np.ones(len(A)), ((A - mu) / sd).values]; B = np.c_[np.ones(len(B)), ((B - mu) / sd).values]
    zr, zq = ref.index.astype(int).values, q.index.astype(int).values
    o = np.argsort(zr); zr, A, yr = zr[o], A[o], np.asarray(yref, float)[o]
    out, p = {}, A.shape[1]
    for K in Ks:
        zp = np.r_[np.full(K, -10 ** 9), zr, np.full(K, 10 ** 9)]  # pads are never among the K nearest
        win = np.searchsorted(zr, zq)[:, None] + np.arange(2 * K)[None, :]  # padded idx = original pos-K .. pos+K-1
        dist = np.abs(zp[win] - zq[:, None]).astype(float)
        srt = np.argsort(dist, 1, kind='stable')[:, :K]
        nb = np.take_along_axis(win, srt, 1) - K; dn = np.take_along_axis(dist, srt, 1)
        w = (1 - (dn / (dn[:, -1:] + 1)) ** 3) ** 3
        Xn, yn = A[nb], yr[nb]  # (n, K, p), (n, K)
        XtW = Xn.transpose(0, 2, 1) * w[:, None, :]
        R = lam * np.eye(p); R[0, 0] = 0
        beta = np.linalg.solve(XtW @ Xn + R, (XtW @ yn[:, :, None]))[:, :, 0]
        out[f'{tag}{K}'] = (B * beta).sum(1)
        out[f'{tag}{K}_res'] = np.sqrt((w * (yn - (Xn * beta[:, None, :]).sum(2)) ** 2).sum(1) / w.sum(1))
    return pd.DataFrame(out, index=q.index)


def label_feats(q, ref, yref, m=5, fams=('lab',)):
    """q, ref: per-zip frames; yref: labels of ref. q must not overlap ref."""
    parts = [] if 'lab' not in fams else [zip_label_feats(q, ref, yref, m)]
    if 'fknn' in fams: parts.append(fknn_feats(q, ref, yref))
    if 'gwr' in fams: parts.append(gwr_feats(q, ref, yref))
    if 'gwr2' in fams: parts.append(gwr_feats(q, ref, yref, Ks=(15, 50, 200), lam=10.0, tag='gwrb'))
    return pd.concat(parts, axis=1)


def zip_label_feats(q, ref, yref, m=5):
    out = {}
    zq, zr = q.index.astype(int).values, ref.index.astype(int).values
    o = np.argsort(zr); zr, yr = zr[o], np.asarray(yref, float)[o]
    K = max(KS)
    zp = np.r_[np.full(K, -10 ** 9), zr, np.full(K, 10 ** 9)]; yp = np.r_[np.zeros(K), yr, np.zeros(K)]  # pads never win
    win = np.searchsorted(zr, zq)[:, None] + np.arange(2 * K)[None, :]  # padded idx = original pos-K .. pos+K-1
    dist = np.abs(zp[win] - zq[:, None]).astype(float)
    o2 = np.argsort(dist, axis=1, kind='stable')[:, :K]
    yn = yp[np.take_along_axis(win, o2, 1)]; dist = np.take_along_axis(dist, o2, 1)
    for k in KS:
        out[f'knn{k}'] = yn[:, :k].mean(1)
        w = 1 / (1 + dist[:, :k])
        out[f'knnw{k}'] = (yn[:, :k] * w).sum(1) / w.sum(1)
        out[f'kd{k}'] = dist[:, k - 1]
    out['knn_std10'] = yn[:, :10].std(1)
    gm = float(np.mean(yref))
    kq, kr = keys(q), keys(ref)
    ys = pd.Series(np.asarray(yref, float))
    for g in kq:
        st = ys.groupby(kr[g]).agg(['sum', 'count'])
        s = st['sum'].reindex(kq[g]).fillna(0).values; n = st['count'].reindex(kq[g]).fillna(0).values
        out[f'te_{g}'] = (s + m * gm) / (n + m)
        out[f'tn_{g}'] = n
    return pd.DataFrame(out, index=q.index)


def oof_label_feats(ref, yref, k=5, seed=1, fams=('lab',)):
    """label features for the reference rows themselves, out-of-fold (each row's features exclude its inner fold)."""
    f = np.random.RandomState(seed).permutation(len(ref)) % k
    parts = [label_feats(ref[f == i], ref[f != i], np.asarray(yref)[f != i], fams=fams) for i in range(k)]
    return pd.concat(parts).loc[ref.index]
