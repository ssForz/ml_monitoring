"""Train a small model and generate drift, quality, fairness, and metric artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
FEATURES = ["age", "annual_income", "debt_ratio", "late_payments"]
TARGET = "defaulted"
SEX = "sex"
RANDOM_STATE = 42


def make_dataset(rows: int = 8_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create stable credit-like data; sex is deliberately excluded from the label rule."""
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 71, size=rows)
    income = np.clip(rng.lognormal(mean=10.65, sigma=0.48, size=rows), 18_000, 180_000)
    debt_ratio = np.clip(rng.beta(2.2, 5.2, size=rows), 0.01, 0.95)
    late_payments = rng.poisson(lam=0.65, size=rows).clip(0, 5)
    sex = rng.choice(["female", "male"], size=rows, p=[0.51, 0.49])

    log_odds = (
        -2.35
        + 2.3 * debt_ratio
        + 0.46 * late_payments
        - 0.000010 * (income - 60_000)
        + 0.012 * (45 - age)
    )
    probability = 1 / (1 + np.exp(-log_odds))
    defaulted = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "age": age,
            "annual_income": income.round(0).astype(int),
            "debt_ratio": debt_ratio.round(4),
            "late_payments": late_payments,
            SEX: sex,
            TARGET: defaulted,
        }
    )


def simulate_drift(frame: pd.DataFrame, seed: int = RANDOM_STATE + 1) -> pd.DataFrame:
    """Shift age by +5 and flip labels to a substantially different class balance."""
    current = frame.copy()
    current["age"] = (current["age"] + 5).clip(upper=85)

    rng = np.random.default_rng(seed)
    desired_rate = 0.48
    labels = current[TARGET].to_numpy(copy=True)
    desired_positives = int(round(len(labels) * desired_rate))
    delta = desired_positives - int(labels.sum())
    candidates = np.flatnonzero(labels == (0 if delta > 0 else 1))
    if delta:
        labels[rng.choice(candidates, size=abs(delta), replace=False)] = 1 if delta > 0 else 0
    current[TARGET] = labels
    return current


def fairness_by_group(y_true: pd.Series, y_pred: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    """Report group selection rate and error rates without treating fairness as one score."""
    rows = []
    for group in sorted(groups.unique()):
        mask = groups.to_numpy() == group
        actual = np.asarray(y_true)[mask]
        predicted = np.asarray(y_pred)[mask]
        positives = actual == 1
        negatives = actual == 0
        rows.append(
            {
                "sex": group,
                "rows": int(mask.sum()),
                "positive_prediction_rate": float(predicted.mean()),
                "true_positive_rate": float(predicted[positives].mean()) if positives.any() else None,
                "false_positive_rate": float(predicted[negatives].mean()) if negatives.any() else None,
                "f1": float(f1_score(actual, predicted, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def generate_artifacts() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    data = make_dataset()
    train, reference = train_test_split(
        data, test_size=0.35, random_state=RANDOM_STATE, stratify=data[TARGET]
    )
    model = RandomForestClassifier(
        n_estimators=180,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(train[FEATURES], train[TARGET])

    current = simulate_drift(reference)
    reference_predictions = model.predict(reference[FEATURES])
    current_predictions = model.predict(current[FEATURES])
    f1 = float(f1_score(current[TARGET], current_predictions, zero_division=0))
    reference_f1 = float(f1_score(reference[TARGET], reference_predictions, zero_division=0))

    # Evidently compares input features and target; prediction is omitted because this
    # report answers whether the observed data distribution changed.
    data_definition = DataDefinition(
        numerical_columns=FEATURES,
        categorical_columns=[TARGET],
    )
    reference_dataset = Dataset.from_pandas(
        reference[FEATURES + [TARGET]], data_definition=data_definition
    )
    current_dataset = Dataset.from_pandas(
        current[FEATURES + [TARGET]], data_definition=data_definition
    )
    drift_report = Report([DataDriftPreset()])
    snapshot = drift_report.run(reference_data=reference_dataset, current_data=current_dataset)
    snapshot.save_html(str(ARTIFACTS / "evidently_drift_report.html"))

    fairness = fairness_by_group(current[TARGET], current_predictions, current[SEX])
    fairness.to_csv(ARTIFACTS / "fairness_by_sex.csv", index=False)
    selection_rates = fairness["positive_prediction_rate"].dropna()
    tprs = fairness["true_positive_rate"].dropna()
    metrics = {
        "model": "RandomForestClassifier",
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "age_shift_years": 5,
        "reference_positive_rate": float(reference[TARGET].mean()),
        "current_positive_rate": float(current[TARGET].mean()),
        "reference_f1": reference_f1,
        "current_f1": f1,
        "f1_alert_threshold": 0.70,
        "demographic_parity_difference": float(selection_rates.max() - selection_rates.min()) if len(selection_rates) > 1 else None,
        "equal_opportunity_difference": float(tprs.max() - tprs.min()) if len(tprs) > 1 else None,
        "fairness_note": "Group metrics are descriptive and do not establish that a model is fair.",
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(model, ARTIFACTS / "model.joblib")
    print("Monitoring artifacts written to:", ARTIFACTS)
    print(json.dumps(metrics, indent=2))
    print("Fairness by sex:")
    print(fairness.to_string(index=False))
    return metrics


def main() -> None:
    generate_artifacts()


if __name__ == "__main__":
    main()
