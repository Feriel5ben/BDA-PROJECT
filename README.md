# Does review sentiment improve weekly demand forecasts? Evidence from Olist

Capstone project for the MSc in Business Data Analytics (module CAPB352) at IBS, University of Buckingham, Budapest. Author: Feriel. Supervisors: Denes and Alan.

## Research question

Do review sentiment and delivery delay help predict weekly demand for a product category, compared with a model that only uses past demand?

Demand is the number of distinct delivered orders per category per week (weeks start on Monday). I forecast 1, 2 and 4 weeks ahead and compare XGBoost with and without sentiment and delay features against two simple baselines: the naive forecast and the 4-week average. Every feature is dated by the moment it becomes known, so the models never see information from the future.

## Results

Short answer: no. Sentiment and delay did not improve the forecasts. The numbers below come from the CSV files in `outputs/tables/`.

- At a one-week horizon the WAPE is about 0.240 for the naive baseline, 0.247 for XGBoost with demand only and 0.259 with sentiment added.
- The paired bootstrap difference for sentiment is about +0.009, with a 95% interval of about -0.005 to +0.028. The interval includes zero. The 2 and 4 week horizons and the robustness checks give the same picture.
- Permutation importance shows the models rely almost entirely on recent demand.
- Review scores mostly track delivery performance and arrive about two weeks after the purchase. They say something about service quality, not about future demand.

## Method

Data: the Olist Brazilian e-commerce public dataset (orders, items, products, category translations and reviews). I kept the 12 categories with at least 40 orders a week, over 79 weeks.

Leakage control: reviews are dated by the week the customer answered, delays by the week of delivery. Three tests check this: a target check, a recomputation check and a truncation test.

Validation: expanding rolling windows, 9 test windows of 4 weeks each, with a purge gap of `h` weeks for longer horizons. The Black Friday week and the holiday window are reported separately.

Models: the two baselines, plus one XGBoost model pooled across categories, trained on four feature sets (A demand only, B plus sentiment, C plus delay, D both). The target is a ratio to recent demand. Hyperparameters come from a random search of 12 configurations, run inside each training window, and the final forecast averages 3 seeds.

Evaluation: MAE, RMSE and WAPE, plus a paired bootstrap over test weeks (2,000 resamples) to see whether differences between models are real.

Explainability: gain importance, permutation importance (PFI) and SHAP values.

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

1. Get the data. Download the "Brazilian E-Commerce Public Dataset by Olist" from Kaggle and put the CSV files in `data/raw/` (for example `olist_orders_dataset.csv`, `olist_order_reviews_dataset.csv`, `olist_order_items_dataset.csv`, `olist_products_dataset.csv` and `product_category_name_translation.csv`). The raw data is not stored in this repository.

2. Install the packages.

   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows; on macOS or Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Run the notebooks in order, from top to bottom (Kernel, Restart and Run All): 01, 02, 03, 04, 05. Each notebook saves its outputs and the next one reads them. Notebooks 04 and 05 tune and fit many models, so they take longer.

Random seeds are fixed for the models and the bootstrap, so a rerun on the same package versions gives the same results.

## Key outputs

| Notebook | Main files |
| --- | --- |
| 02 | `outputs/tables/02_category_summary.csv`, `02_lagged_correlations.csv` |
| 03 | `outputs/tables/03_baseline_summary.csv`, `03_baseline_summary_no_black_friday.csv`, `03_baseline_fold_scores.csv` |
| 04 | `outputs/tables/04_model_comparison_h1.csv`, `04_wape_by_category_h1.csv`, `04_tuning_log_h1.csv`, `04_predictions_h1.csv` |
| 05 | `outputs/tables/05_overall_by_horizon.csv`, `05_evidence_table.csv` and the `05_*` figures |

## Use of AI

I used AI assistance for the code, which falls under Level 4 of the programme's rules (free use, documented and disclosed). I wrote the report text myself and used AI only for ideas and structure (Level 2). The details are in `AI-logs.md`.

## Data source and licence

The data comes from Olist's Brazilian E-Commerce Public Dataset on Kaggle and is anonymised. The dataset page lists the licence as CC BY-NC-SA 4.0; check it there for the current terms.
