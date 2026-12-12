# Does review sentiment improve weekly demand forecasts? Evidence from Olist

MSc Business Data Analytics capstone (module CAPB352), IBS, University of Buckingham, Budapest.
Author: Feriel. Supervisors: Denes and Alan.

## Research question

Do review sentiment and delivery delay improve weekly demand forecasts per product category, compared with a model that uses past demand only?

Demand is the number of distinct delivered orders per category per Monday-start week, forecast 1, 2 and 4 weeks ahead. The study compares XGBoost with and without sentiment and delay features against two simple baselines (naive and 4-week average), using a design that avoids data leakage.

## Main findings

The numbers below come from `outputs/tables/`; check them against the files before quoting.

- No evidence that sentiment or delay improves forecasts. At a one-week horizon the WAPE is about 0.240 (naive), 0.247 (XGBoost, demand only) and 0.259 (with sentiment).
- The paired bootstrap difference for sentiment is about +0.009 with a 95% interval of about -0.005 to +0.028, so it includes zero. Results at 2 and 4 weeks and the robustness checks point the same way.
- Permutation importance shows the models use almost only recent demand.
- Review scores mostly reflect delivery performance and arrive about two weeks after the purchase, so they work as a service-quality signal rather than a demand signal.

## Method in brief

- **Data:** the Olist Brazilian e-commerce public dataset (orders, items, products, category translation, reviews). 12 categories with at least 40 orders per week, 79 weeks.
- **Leakage control:** every signal is dated by the moment it becomes known (reviews by answer week, delays by delivery week). Three tests: target check, recomputation check, truncation test.
- **Validation:** expanding rolling windows, 9 test windows of 4 weeks, with a purge gap of `h` weeks for longer horizons. The Black Friday week and the holiday window are reported separately.
- **Models:** naive and 4-week-average baselines; pooled XGBoost with four feature sets (A demand, B plus sentiment, C plus delay, D both); ratio target; random search of 12 configurations tuned inside each training window; 3 seeds averaged.
- **Evaluation:** MAE, RMSE and WAPE; paired bootstrap over test weeks (2,000 resamples).
- **Explainability:** gain importance, permutation importance (PFI) and SHAP values.

## Repository structure

```
BDA-PROJECT/
├── notebooks/
│   ├── 01_data_preparation.ipynb       cleaning and the weekly model table
│   ├── 02_eda.ipynb                    exploratory analysis
│   ├── 03_features_baselines.ipynb     features, rolling windows, baselines
│   ├── 04_xgboost_models.ipynb         XGBoost feature sets, tuning, bootstrap (h = 1)
│   └── 05_horizons_xai_robustness.ipynb  horizons 2 and 4, robustness, PFI and SHAP
├── src/
│   ├── forecast_utils.py               folds, metrics, baselines, bootstrap
│   └── modelling.py                    experiment runner, tuning, importance, SHAP
├── outputs/
│   ├── figures/                        PNG figures, named by notebook number
│   └── tables/                         CSV result tables, named by notebook number
├── data/
│   ├── raw/                            Olist CSV files (not in Git)
│   └── processed/                      generated tables and configs (not in Git)
├── AI-logs.md                          log of AI assistance
├── requirements.txt
└── README.md
```

## How to reproduce

1. **Get the data.** Download the "Brazilian E-Commerce Public Dataset by Olist" from Kaggle and place the CSV files in `data/raw/` (for example `olist_orders_dataset.csv`, `olist_order_reviews_dataset.csv`, `olist_order_items_dataset.csv`, `olist_products_dataset.csv`, `product_category_name_translation.csv`). The raw data is not stored in this repository.
2. **Install the packages.**

   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows; on macOS or Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run the notebooks in order**, from top to bottom (Kernel, Restart and Run All): 01, 02, 03, 04, 05. Each notebook saves its outputs and the next one reads them. Notebooks 04 and 05 tune and fit many models and take longer to run.

Fixed random seeds are used for the models and the bootstrap, so the results are reproducible on the same package versions.

## Key outputs

| Notebook | Main files |
| --- | --- |
| 02 | `outputs/tables/02_category_summary.csv`, `02_lagged_correlations.csv` |
| 03 | `outputs/tables/03_baseline_summary.csv`, `03_baseline_summary_no_black_friday.csv`, `03_baseline_fold_scores.csv` |
| 04 | `outputs/tables/04_model_comparison_h1.csv`, `04_wape_by_category_h1.csv`, `04_tuning_log_h1.csv`, `04_predictions_h1.csv` |
| 05 | `outputs/tables/05_overall_by_horizon.csv`, `05_evidence_table.csv` and the `05_*` figures |

## Use of AI

AI assistance followed the programme's rules: code was written with AI help (Level 4: free use, documented and disclosed) and the report text is written by me (AI used for ideas and structure only, Level 2). Details are in `AI-logs.md`.

## Data source and licence

Olist, Brazilian E-Commerce Public Dataset, published on Kaggle (licence CC BY-NC-SA 4.0 as stated on the dataset page; please check it there). The data are anonymised.
