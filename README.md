# AI Job Market Analysis and Salary Prediction with Explainable Machine Learning

Capstone Project 2, BSc (Hons) in Data Analytics, School of Computing and Artificial Intelligence, Sunway University.
Author: Addison Loo Jie Wen.

This project predicts annual salaries for AI and data roles in 87 countries, explains the predictions with SHAP, and tests whether a salary model trained without South-eastern Asian (SEA) data can be trusted for Malaysia. It follows the CRISP-DM process and is implemented in Python.

## Key results

| Result | Value |
|---|---|
| Records analysed | 159,182 (2024 and 2025) |
| Models compared | 13 regressors in four families |
| Selected model | CatBoost, chosen on cross-validated RMSE |
| Test RMSE / MAE | USD 46,028 / USD 29,631 |
| Test MAPE | 32.4 percent |
| Test R² (log scale) | 0.724, which is 98.4 percent of the 0.736 ceiling set by identical records |
| Improvement over baseline | RMSE 15.7 percent below the country and experience median baseline |
| Share of SHAP attribution from location | 52.5 percent (GDP per capita, country and city) |
| Senior premium over entry level | 52 percent in Malaysia against 19 percent in the United States |
| Model trained without Malaysian data | Overstates Malaysian salaries by a factor of 2.47 |

The full method, results and discussion are in the final report, which is available on request. Every figure and table is in `outputs_final/`.

## Repository structure

```
data/
  Global_AI_Salary_-_CP2_Dataset.csv   Dataset (159,182 records, 16 columns)
notebooks/
  cp2_utils.py                         Shared paths, seed, category orders and preprocessing pipeline
  01_preprocessing_eda.ipynb           Profiling, cleaning and exploratory analysis
  02_modelling.ipynb                   Tuning, training and evaluation of 13 models
  03_explainability.ipynb              TreeSHAP global and local explanations by market
  04_transfer_analysis.ipynb           Leave-region-out and leave-one-country-out transfer tests
outputs_final/
  figures/                             Every figure used in the report
  tables/                              Every table used in the report
```

## How to run

1. Install Python 3.13 and the libraries in `requirements.txt`:
   ```
   pip install -r requirements.txt
   ```
2. Run the notebooks in order from `01` to `04`. Each notebook reads the outputs of the ones before it.
3. Outputs are written to `outputs_final/`. Fitted models are cached in `outputs_final/models/`, which is not stored in this repository because the files are large; they are rebuilt on the first run.

A full run took about two hours on a laptop limited to two processor threads with no GPU, most of it in `02_modelling.ipynb`. To check that everything runs before committing to a full run, set `CP2_QUICK=1`; every notebook then runs on a small sample with small models and writes to a separate `outputs_quick/` folder so that its numbers cannot be mistaken for results.


## Copyright

Copyright © 2026 Addison Loo Jie Wen. All rights reserved. No licence is granted to copy, modify or redistribute the code, data or outputs in this repository without permission.
