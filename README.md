# Sales Forecasting & Demand Intelligence System

An end-to-end analysis of 4 years of Superstore order-level sales data: exploratory analysis, time-series decomposition, three forecasting models, anomaly detection, product demand clustering, and an interactive Streamlit dashboard.

## Project Structure

| File | Description |
| --- | --- |
| `train.csv` | Raw order-level sales data (9,800 rows, 2015–2018) |
| `analysis.ipynb` | Main analysis notebook — Tasks 1–6 (EDA, decomposition, forecasting, anomaly detection, clustering) |
| `app.py` | Streamlit dashboard — Task 7 (interactive version of the notebook's key outputs) |
| `requirements.txt` | Python dependencies |
| `summary.docx` | Executive summary for non-technical stakeholders (Head of Supply Chain / CFO) |

## Dataset

Order-level sales records from a Superstore, covering **2015–2018**:
- 9,800 rows, 18 columns (order/ship dates, customer segment, region, category, sub-category, product, sales amount, etc.)
- No duplicate rows; only `Postal Code` has missing values (11 rows), unused in modeling

## Tasks Covered

**Task 1 — Data Loading & Exploratory Analysis**
- Highest-revenue category: Technology (~$827K), narrowly ahead of Furniture (~$729K) and Office Supplies (~$705K)
- Most consistent regional growth: East (lowest YoY volatility); South is the most volatile
- Average shipping delay: ~4.0 days, consistent across regions
- Seasonality: November, September, and December are consistently the strongest months; January/February the weakest

**Task 2 — Time Series Decomposition**
- Additive decomposition (trend / seasonality / residual) on monthly sales
- Gentle upward trend over 4 years, strong annual seasonal cycle, largest unexplained residuals around May/September in some years
- ADF stationarity test on the raw monthly series

**Task 3 — Forecasting Model Comparison**
Three models trained on 45 months, evaluated on the last 3 held-out months:

| Model | MAE ($) | RMSE ($) | MAPE | Verdict |
| --- | --- | --- | --- | --- |
| SARIMA (1,0,1)(1,1,1,12) | 20,581 | 22,191 | 21.9% | Baseline |
| Prophet | 20,296 | 22,487 | 21.9% | Comparable |
| **XGBoost** | **18,537** | **20,599** | **19.0%** | **Recommended** |

XGBoost (lag features + rolling mean + calendar features) wins on all three metrics and is used for all downstream forecasting.

**Task 4 — Category & Region-Level Forecasting**
- Recursive 3-month XGBoost forecasts per segment
- Furniture shows the strongest forecasted growth, followed by East and West regions; Technology and Office Supplies grow more modestly

**Task 5 — Anomaly Detection**
- Isolation Forest + rolling z-score (4-week window) on weekly sales
- 11 anomalous weeks flagged by Isolation Forest, incl. Black Friday/Cyber Monday 2018, a large one-off order in March 2015, and a recurring September spike
- The two methods disagree — the short rolling window in the z-score method dampens its sensitivity to spikes

**Task 6 — Product Demand Segmentation**
- K-Means (k=4, chosen via elbow method) on total sales, growth rate, volatility, and average order value across 17 sub-categories
- Segments: High Volume/Stable, Growing Demand (Copiers), Declining Demand (Machines), Low Volume/Stable — each with a recommended stocking strategy

**Task 7 — Interactive Dashboard (`app.py`)**
Streamlit app with four pages:
1. **Sales Overview** — filterable yearly/monthly trends, sales by region and category
2. **Forecast Explorer** — on-demand XGBoost forecast for any category/region, 1–3 months ahead, with test-set MAE/RMSE
3. **Anomaly Report** — weekly sales chart with Isolation Forest and z-score anomalies overlaid
4. **Demand Segments** — PCA-projected cluster plot and sub-category → segment table

## 3-Month Forecast (XGBoost, headline numbers)

| Month | Forecast | Approx. Range |
| --- | --- | --- |
| January 2019 | $45,100 | $26,500 – $63,600 |
| February 2019 | $27,300 | $8,800 – $45,800 |
| March 2019 | $55,700 | $37,200 – $74,200 |

## Business Recommendations

1. Build extra safety stock ahead of November/September/December — these months run 2–3x a slow month like January.
2. Investigate the recurring September and Black-Friday-week spikes to confirm whether a small number of large accounts drive them.
3. Reallocate part of the Machines stocking budget toward Copiers and Furniture, the clearest growth segments next quarter.

## Limitations

All models were trained on only 45 months of data and validated on 3 held-out months — a small sample for a business this seasonal. Forecast errors of $18–20K/month (~19–22% of typical monthly sales) should be treated as planning ranges, not guarantees. Refresh forecasts monthly and re-validate model choice each quarter.

## Setup & Usage

```bash
pip install -r requirements.txt
jupyter notebook analysis.ipynb   # full analysis
streamlit run app.py                    # interactive dashboard
```

Requires `train.csv` in the same directory as `app.py` / the notebook.

### Dependencies
`pandas`, `numpy`, `matplotlib`, `seaborn`, `statsmodels`, `prophet`, `xgboost`, `scikit-learn`, `streamlit`

## Full Report

See `summary.docx` for the complete executive summary, including key findings, model comparison, anomaly detail, and demand segmentation tables, written for a supply-chain / finance audience.
