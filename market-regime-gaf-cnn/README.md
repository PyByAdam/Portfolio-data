# Market Regime Classification with Gramian Angular Fields + CNN — an honest failure analysis

> **TL;DR — this project failed, and this repo documents why.** The CNN never beat the classical baselines, and the Random Forest's 99.8% accuracy is not a result — it is a symptom of **label leakage**. The notebook is kept as a negative result with a full diagnosis, because knowing *why* an ML experiment produced fake numbers is more valuable than the numbers themselves.

## What the project attempted

Classify financial market regimes (**Bull / Bear / Volatile**) from daily price windows by encoding each window as a 2-D image with the **Gramian Angular Field** transform (Wang & Oates, IJCAI 2015), then training CNNs on the images:

1. Download 10 years of daily prices (S&P 500, NASDAQ, AAPL, BTC-USD, GLD) via `yfinance`.
2. Slice into sliding windows (length 32, stride 4) and label each window by thresholding its mean log-return μ and annualized volatility σ.
3. Encode windows as 31×31 GAF images (`pyts`).
4. Compare: Logistic Regression and Random Forest on hand-crafted statistical features vs. a small CNN vs. fine-tuned MobileNetV2.
5. Ablation study + Grad-CAM explainability.

## What actually happened

| Model | Accuracy | F1-macro | Honest reading |
|---|---|---|---|
| Random Forest | 0.998 | 0.998 | fake — label leakage |
| Logistic Regression | 0.942 | 0.942 | fake — same leakage |
| MobileNetV2 (transfer) | 0.401 | 0.343 | barely above chance |
| CNN on GAF images | 0.339 | 0.169 | collapsed to a single class |

## Why the numbers lie

Section 10.1 of the notebook demonstrates each failure mode in a few lines of code:

**1. Label leakage (why 99.8% is fake).** The labels are deterministic threshold functions of two statistics — μ = mean(r) and σ = std(r) — computed on each window. The baselines' input features *contain exactly those two statistics*. The Random Forest is not recognizing market regimes; it is re-applying two thresholds to the variables that define the label. A RF trained on only those 2 features reproduces the full 99.82% score exactly.

**2. Temporal leakage (why everything is inflated).** With window=32 and stride=4, neighboring windows share 28 of 32 points. A random stratified split scatters these near-duplicates across the train/test boundary: a trivial 1-NN classifier on raw returns — zero generalization, pure neighbor lookup — already scores 59.9% against a 34% chance level. Every number in the notebook benefits from this redundancy.

**3. The GAF representation destroys the signal (why the CNN collapsed).** `pyts`' `GramianAngularField` min–max rescales each window to [-1, 1] *individually*, erasing the window's amplitude and mean level — i.e. precisely σ and μ, the only two statistics that define the label. The notebook shows that a window and the same window with 5× volatility produce *strictly identical* GAF images (max pixel difference: 0.0). The CNN was asked to predict a label from a representation in which the label-defining information had been removed; it collapsed to the majority class (frozen validation accuracy, F1-macro ≈ 0.17), while rising train accuracy showed pure memorization.

**The comparison itself was invalid**: the baselines received the label-defining variables raw, the CNN received a representation where they had been erased. 0.998 vs. 0.339 compares two information leaks pointing in opposite directions — it says nothing about GAF+CNN for finance.

## What a valid experiment would look like

1. **Predictive labels, not descriptive ones** — predict the *next* window's regime, not statistics of the input window itself.
2. **Temporal split with an embargo** (purged split) — never a random split over overlapping sliding windows.
3. **Scale-preserving encoding** — normalize with global bounds fitted on train (or add an amplitude channel) instead of per-window min–max before the GAF.
4. **Equal-information baselines** — every model sees the same inputs, or the comparison tests nothing.
5. **Collapse checks from the first run** — a validation accuracy frozen for 9 straight epochs and a degenerate F1-macro should stop an experiment immediately.

## Lessons learned

A 99.8% score on financial data is not a result, it is an alarm. The three checks in section 10.1 (degenerate baseline, 1-NN probe, representation-invariance test) take ten lines of code and should run *before* any training. They are now my default checklist before trusting any model metric.

## Repository structure

```
market-regime-gaf-cnn/
├── Market_Regime_GAF_CNN.ipynb   # full pipeline + failure diagnosis (§10.1, §12)
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Market_Regime_GAF_CNN.ipynb   # Run All executes top-to-bottom (~5 min with GPU)
```

Data is downloaded from Yahoo Finance at run time (fixed date range 2014–2024); if the network is unavailable, the notebook falls back to a simulated regime-switching geometric Brownian motion.

## References

1. Wang, Z., Oates, T. — *Imaging Time-Series to Improve Classification and Imputation*, IJCAI 2015.
2. Sezer, O. B., Ozbayoglu, A. M. — *Algorithmic Financial Trading with Deep CNNs*, Applied Soft Computing 2018.
3. Barra, S. et al. — *Deep Learning and Time Series-to-Image Encoding for Financial Forecasting*, IEEE/CAA 2020.
4. Selvaraju, R. R. et al. — *Grad-CAM: Visual Explanations from Deep Networks*, ICCV 2017.
5. López de Prado, M. — *Advances in Financial Machine Learning* (purged cross-validation, embargo), Wiley 2018.

---
**Author:** Adam Fehmoun — DSIA engineering student @ ESIEE Paris — adamitos.feh@gmail.com
