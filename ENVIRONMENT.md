# Computational environment

## Where the final runs were executed

| runs | machine |
|---|---|
| all neural-network and TabPFN runs (77 of 91; one exception below) | Kaggle Notebooks, private script kernels, **1 × NVIDIA Tesla T4 (16 GB)**, 4 vCPU, Linux (Kaggle's standard Python Docker image as of 31 Oct – 1 Nov 2026) |
| `n_emb250_eb_nf10` (fold seed 0) | laptop below |
| LightGBM runs (`l_xs_bl_*`, 13 runs, CPU, `n_jobs` 4) | laptop: Intel Core i5-13420H, 16 GB RAM, NVIDIA GeForce RTX 4050 Laptop GPU, Windows 11 Home (build 26300), Python 3.13.7 |
| blending (`blend.py`) | laptop, CPU, a few seconds |

Kernel internet was off except for the TabPFN kernels (`pip install tabpfn==9.2.0` and the one-time download of the
public TabPFN v2 weights). The kernels attach only the competition data.

## Library versions

`requirements.txt` lists what is needed. Versions I can state exactly:

| package | version | source |
|---|---|---|
| Python | 3.13.7 | laptop |
| numpy / pandas / scipy / scikit-learn | 2.5.4 / 3.1.1 / 1.18.1 / 1.9.1 | laptop (current; blend rebuilt byte-identically with these on 2026-12-15) |
| tabpfn | 9.2.0, model version `v2` | pinned in the kernel (`kjob.py make … tabpfn==9.2.0`) |
| kaggle (CLI) | 2.2.5 | laptop |

**Not recorded.** The Kaggle Docker image's exact PyTorch / CUDA / NumPy versions at run time were not logged, and
the LightGBM build used on the laptop in October has since been removed from that machine, so its exact version cannot
be read back. The code uses only long-stable APIs (`LGBMRegressor`, `torch.nn`, `AdamW`, `OneCycleLR`,
`QuantileTransformer`, `scipy.optimize.nnls`), so any recent release works: LightGBM ≥ 4.0, PyTorch ≥ 2.2 with CUDA,
scikit-learn ≥ 1.4.

## Run time (measured, from `oof/scores.tsv`, Tesla T4)

| member | one 10-fold CV run | one test-only run |
|---|---|---|
| `n_e250`, `n_emb250` | ~31 min | ~3 min |
| `n_lab250` | ~28 min | ~3 min |
| `n_w64nd` / `n_w128e250` | ~17 / ~13 min | ~1–2 min |
| `t_free` (TabPFN v2) | ~6 min | ~50 s |
| `l_xs_bl` (LightGBM, CPU) | ~1 min | ~10 s |

Total for all 91 runs: about 9 GPU-hours on one T4 plus ~15 minutes of CPU. Peak GPU memory is well under 16 GB; the
data are tiny (8,534 rows), so RAM and disk needs are negligible (< 100 MB of outputs).

## Determinism

Fold splits, inner folds, model seeds and batch order are seeded (`fold_seed`, `random_state`, `torch.manual_seed`).
GPU training is still not bit-reproducible across hardware and library builds; see "What to expect from a full
retrain" in the README. Rebuilding the submission from the saved prediction files (`repro/blend19_tb.sh`) is exact.
