import os, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(os.environ.get('HP_ROOT', Path(__file__).resolve().parent.parent))  # HP_ROOT: Kaggle kernel runs
Y = 'AffordabilityPercentageTrue'
NUM = ['SampleSize', 'RentIndex', 'AnnualMedianHouseholdIncome', 'OwnerPercent', 'RenterPercent',
       'MedianHomeLengthofResidence', 'AvgNumberofChildren', 'AvgNumberofAdults', 'AvgHouseholdSize',
       'AvgGenerationsinHousehold', 'YoungAdultinHouseholdPercent', 'SeniorAdultinHouseholdPercent']


def load():
    """Returns (may, jun, jul) indexed by Zip, may/jun in the same zip order. jul = all test zips + `seen` flag."""
    tr = pd.read_csv(ROOT / 'data/train.csv', dtype={'Zip': str})
    te = pd.read_csv(ROOT / 'data/test.csv', dtype={'Zip': str})
    may = tr[tr.Month == '5/1/2026'].set_index('Zip')
    jun = tr[tr.Month == '6/1/2026'].set_index('Zip')
    jul = te.set_index('Zip')
    jul['seen'] = jul.index.isin(jun.index)
    assert len(may) == len(jun) == jul.seen.sum() and jun.index.isin(may.index).all()
    return may, jun.loc[may.index], jul


def zip_folds(zips, k=5, seed=0):
    """fold id per zip (each zip is one row in the per-zip tables, so this is a group split)."""
    return np.random.RandomState(seed).permutation(len(zips)) % k


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
