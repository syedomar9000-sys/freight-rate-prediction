from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression


ROOT = Path(__file__).resolve().parent
OCTOBER_START = pd.Timestamp("2025-10-01")
EXPECTED_VALIDATION_LOADS = 12_000


def make_features(rows, weight_median, equipment_columns):
    """Use the training median and the same equipment columns for every split."""
    numeric = rows[["distance", "weight"]].fillna({"weight": weight_median})
    equipment = pd.get_dummies(rows["equipment"], dtype=int)
    equipment = equipment.reindex(columns=equipment_columns, fill_value=0)
    return numeric.join(equipment)


def train_model(rows):
    """Learn preprocessing and model coefficients from labeled rows only."""
    weight_median = rows["weight"].median()
    equipment_columns = pd.get_dummies(rows["equipment"], dtype=int).columns
    features = make_features(rows, weight_median, equipment_columns)
    model = LinearRegression().fit(features, rows["posted_rate"])
    return model, weight_median, equipment_columns


def predict_rates(rows, model, weight_median, equipment_columns):
    return model.predict(make_features(rows, weight_median, equipment_columns))


def save_validation_predictions(model, weight_median, equipment_columns):
    loads = pd.read_csv(ROOT / "validation.csv")
    template = pd.read_csv(ROOT / "validation-predictions-template.csv")
    for ids in (loads["load_id"], template["load_id"]):
        if len(ids) != EXPECTED_VALIDATION_LOADS or ids.isna().any() or not ids.is_unique:
            raise ValueError("Validation and template must each have 12,000 unique load IDs.")
    if set(loads["load_id"]) != set(template["load_id"]):
        raise ValueError("Validation and template load IDs do not match.")

    rates = predict_rates(loads, model, weight_median, equipment_columns)
    rates_by_id = pd.Series(rates, index=loads["load_id"])
    template["predicted_rate"] = template["load_id"].map(rates_by_id)
    template[["load_id", "predicted_rate"]].to_csv(
        ROOT / "validation_predictions.csv", index=False
    )
    print(f"Saved {len(template):,} final predictions in template order.")


def main():
    data = pd.read_csv(ROOT / "train-test.csv")
    dates = pd.to_datetime(data["date"])
    training = data.loc[dates < OCTOBER_START]
    october = data.loc[dates >= OCTOBER_START]

    # Hold out October to evaluate predictions on later shipments.
    validation_model = train_model(training)
    october_predictions = predict_rates(october, *validation_model)
    mae = (october["posted_rate"] - october_predictions).abs().mean()
    print(f"October MAE (distance + weight + equipment): {mae:.2f}")

    # Refit the same method on all labeled data before predicting Nov–Dec.
    final_model = train_model(data)
    save_validation_predictions(*final_model)

    december = pd.read_csv(ROOT / "december-chart-inputs.csv")
    december["predicted_rate"] = predict_rates(december, *final_model)
    december.to_csv(ROOT / "december_chart_predictions.csv", index=False)
    print(f"Saved {len(december)} predictions for the December chart.")


if __name__ == "__main__":
    main()
