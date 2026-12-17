# Freight rate prediction

Linear regression using distance, weight, and equipment type. Trained and tested chronologically, then refit on all labeled data.

## Reproduce

Use Python 3.12. Copy the files supplied by Spotter into the same folder as `explore.py` using these local names:

| Supplied input | Local filename |
| --- | --- |
| `data/train_test.csv` | `train-test.csv` |
| `data/validation.csv` | `validation.csv` |
| `data/validation_predictions_template.csv` | `validation-predictions-template.csv` |
| `data/december_chart_inputs.csv` | `december-chart-inputs.csv` |

Inputs, generated predictions, and Spotter's scorer are not included in this code-only package.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python explore.py
```

The script saves `validation_predictions.csv` in template order and `december_chart_predictions.csv` with all original chart columns. With Spotter's supplied `score.py` in the same folder, verify the outputs and generate the figure:

```bash
python score.py --predictions validation_predictions.csv --december-predictions december_chart_predictions.csv
```

## Validation

The model trained on 43,147 January–September 2025 rows and achieved a mean absolute error (MAE) of $148.96 on 4,853 October rows. The final model uses the same features and was refit on all 48,000 January–October rows. Spotter holds the true November–December rates; no final MAE is claimed.
