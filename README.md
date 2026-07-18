# ESG Score Analyzer

A Python machine learning tool that clusters 40 large-cap companies by ESG (Environmental, Social, Governance) profile using k-means, and statistically tests whether ESG scores predict financial performance (ROE, P/E, stock returns).

## Features

- **K-means clustering** on E/S/G pillar scores with StandardScaler normalization
- **Auto cluster selection** — elbow method + silhouette score to find optimal k
- **ESG → performance regression** — OLS tests of ESG vs. ROE, P/E, and 1-year returns with R² and p-values
- **Sector ESG ranking** — pillar-level comparison across 6 sectors
- **Leaders & laggards** — top 5 and bottom 5 ESG performers identified
- **6-panel visual report** — cluster scatter, elbow/silhouette curves, regression plots, sector bars
- **CSV export** — clustered dataset for further analysis

## Sample findings

```
CLUSTER SUMMARY:
                n  avg_esg  avg_roe  avg_return
ESG Leaders    26     72.5     34.8        20.4
Above Average  14     58.6     16.1        10.5

ESG → FINANCIAL PERFORMANCE REGRESSIONS:
ROE          R²=0.072  p=0.0944  (not significant)
P/E Ratio    R²=0.113  p=0.0335  (SIGNIFICANT)
1yr Return   R²=0.015  p=0.4478  (not significant)

SECTOR ESG RANKING:
Technology   74.7  |  Healthcare  71.2  |  Financials  68.1
Consumer     67.0  |  Industrials 63.9  |  Energy      58.0
```

The significant ESG→P/E relationship suggests markets award valuation premiums to high-ESG companies — consistent with published academic findings.

## Quick start

```bash
pip install -r requirements.txt

# Auto-select optimal clusters
python esg_analyzer.py

# Force 4 clusters
python esg_analyzer.py --clusters 4
```

## Files

| File | Description |
|------|-------------|
| `esg_analyzer.py` | Main analysis — clustering, regression, sector ranking, report |
| `esg_data.py` | ESG + financial dataset for 40 companies across 6 sectors |
| `requirements.txt` | Python dependencies |

## Methodology

1. **Standardize** E/S/G pillar scores (z-score normalization)
2. **Select k** via silhouette score maximization over k=2..8
3. **Cluster** with k-means (n_init=10, fixed random state for reproducibility)
4. **Label clusters** by average total ESG (Leaders → Laggards)
5. **Regress** financial metrics on total ESG using scipy OLS
6. **Total ESG** = 40% Environmental + 30% Social + 30% Governance

## Upgrade to live data

```python
import yfinance as yf

# ESG scores (when available)
ticker = yf.Ticker("AAPL")
esg = ticker.sustainability

# Financials
info = ticker.info
roe  = info.get("returnOnEquity")
pe   = info.get("trailingPE")
```

Or use dedicated ESG APIs: ESG Book, Sustainalytics, MSCI ESG Ratings.

## Resume description

> **ESG Score Analyzer** | Python, scikit-learn | [GitHub]
> ML-driven ESG analysis of 40 large-cap companies. K-means clustering on standardized E/S/G pillar scores with silhouette-based optimal cluster selection; OLS regression testing ESG's relationship to ROE, P/E, and stock returns (finding a statistically significant ESG→P/E valuation premium, p<0.05). Includes sector-level pillar comparison and a 6-panel matplotlib report.
