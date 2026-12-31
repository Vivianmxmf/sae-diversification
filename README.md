# Sparse Autoencoders as Implicit Diversification Regularisers for Cross-Sectional Cryptocurrency Returns

**Weijia Han and Lisha Qu** · University of Washington

ICAIF 2026 · [Paper](https://arxiv.org/abs/2610.39205) · [DOI](https://doi.org/10.1145/3858063.3858690)

We rank cryptocurrencies by daily returns reconstructed by a sparse autoencoder
(SAE), go long the bottom fifth and short the top fifth. Across five test windows,
the SAE portfolios averaged **23% lower volatility** than PCA portfolios with the
same number of factors. Simple reversal still earned a higher Sharpe ratio.

## Quickstart

Run the five-fold comparison on synthetic prices with Python 3.12 and a CPU.

```bash
git clone https://github.com/Vivianmxmf/sae-diversification.git
cd sae-diversification
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --demo
```

The demo uses 16 factors and one seed. It reports annualised volatility and
Sharpe ratio (SR) on rank scores. **Reduction (%)** is the volatility reduction
relative to PCA. Run `python -m unittest` to check the implementation.

## Your data

Market data is not included. Supply a CSV of daily closes with a `date` column
(`YYYY-MM-DD`) and one column per asset. Leave missing prices blank. The full-sample
filter keeps assets with at least 252 returns and days with at least 50 observations.

```bash
python run.py --prices closes.csv
```

The default uses 128 factors, λ = 0.1 and five seeds. For smaller panels, add
`--factors 32`. Training uses past data with early stopping and the original
experiment’s 100-epoch cap. Use `--epochs 50` for the limit stated in Section 3.3.

Portfolios assume same-close entry without trading costs. Missing next-day
scores count as zero and never change the previous day’s holdings.

## Citation

```bibtex
@inproceedings{han2026sparse,
  author    = {Han, Weijia and Qu, Lisha},
  title     = {Sparse Autoencoders as Implicit Diversification Regularisers for Cross-Sectional Cryptocurrency Returns},
  booktitle = {Proceedings of the 7th ACM International Conference on AI in Finance},
  year      = {2026},
  doi       = {10.1145/3858063.3858690}
}
```
