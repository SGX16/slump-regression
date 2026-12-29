from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


GROUPS = ["45D150", "45D175", "45D200", "60D200"]
CATEGORICAL_COLUMNS = ["mixdecription", "mixcode", "material_pair"]


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Avoid problems caused by °C and m³ being displayed with the wrong encoding."""
    rename = {}
    for column in frame.columns:
        lowered = column.lower()
        if lowered.startswith("temperature"):
            rename[column] = "temperature"
        elif lowered.startswith("cubicmetres"):
            rename[column] = "cubicmetres"
    return frame.rename(columns=rename)


def parse_materials(raw: object) -> dict[str, object]:
    try:
        materials = json.loads(raw) if isinstance(raw, str) else []
    except (json.JSONDecodeError, TypeError):
        materials = []

    names = []
    designs = []
    actuals = []
    maxima = []
    relative_errors = []
    utilizations = []

    for material in materials:
        name = str(material.get("materialName", "UNKNOWN"))
        design = float(material.get("design", 0.0) or 0.0)
        actual = float(material.get("act", 0.0) or 0.0)
        maximum = float(material.get("max", 0.0) or 0.0)
        names.append(name)
        designs.append(design)
        actuals.append(actual)
        maxima.append(maximum)
        relative_errors.append((actual - design) / design if design else 0.0)
        utilizations.append(actual / maximum if maximum else 0.0)

    design_sum = float(sum(designs))
    actual_sum = float(sum(actuals))
    maximum_sum = float(sum(maxima))
    absolute_errors = [abs(value) for value in relative_errors]

    return {
        "material_pair": "+".join(sorted(names)) if names else "UNKNOWN",
        "material_count": len(names),
        "material_design_sum": design_sum,
        "material_act_sum": actual_sum,
        "material_max_sum": maximum_sum,
        "material_act_design_ratio": actual_sum / design_sum if design_sum else 0.0,
        "material_act_max_ratio": actual_sum / maximum_sum if maximum_sum else 0.0,
        "material_mean_relative_error": float(np.mean(relative_errors))
        if relative_errors
        else 0.0,
        "material_mean_abs_relative_error": float(np.mean(absolute_errors))
        if absolute_errors
        else 0.0,
        "material_max_abs_relative_error": float(max(absolute_errors))
        if absolute_errors
        else 0.0,
        "material_error_spread": float(np.std(relative_errors))
        if relative_errors
        else 0.0,
        "material_min_utilization": float(min(utilizations)) if utilizations else 0.0,
        "material_max_utilization": float(max(utilizations)) if utilizations else 0.0,
    }


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = normalize_columns(frame.copy())
    material_features = pd.DataFrame(
        [parse_materials(value) for value in frame["materials"]]
    )

    result = pd.DataFrame(index=frame.index)
    result["mixdecription"] = frame["mixdecription"].fillna("UNKNOWN").astype(str)
    result["mixcode"] = frame["mixcode"].fillna("UNKNOWN").astype(str)
    result["temperature"] = pd.to_numeric(frame.get("temperature"), errors="coerce")
    result["roadmile"] = pd.to_numeric(frame.get("roadmile"), errors="coerce")
    result["cubicmetres"] = pd.to_numeric(frame.get("cubicmetres"), errors="coerce")

    for column in material_features.columns:
        result[column] = material_features[column].to_numpy()

    cubic = result["cubicmetres"].replace(0, np.nan)
    result["material_design_per_m3"] = result["material_design_sum"] / cubic
    result["material_act_per_m3"] = result["material_act_sum"] / cubic
    return result.replace([np.inf, -np.inf], np.nan)


def make_pipeline(model: object, features: pd.DataFrame) -> Pipeline:
    numeric_columns = [
        column for column in features.columns if column not in CATEGORICAL_COLUMNS
    ]

    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric, numeric_columns),
            ("categorical", categorical, CATEGORICAL_COLUMNS),
        ]
    )
    return Pipeline([("preprocessing", preprocessing), ("model", model)])


def candidate_models() -> dict[str, object]:
    return {
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=600,
            min_samples_leaf=2,
            max_features=0.85,
            random_state=2026,
            n_jobs=-1,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=600,
            min_samples_leaf=2,
            max_features=0.85,
            random_state=2026,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=2,
            loss="huber",
            random_state=2026,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=2026,
        ),
    }


def train(data_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows = []
    prediction_rows = []

    for group in GROUPS:
        train_path = data_dir / f"{group}train.csv"
        test_path = data_dir / f"{group}test.csv"
        if not train_path.is_file() or not test_path.is_file():
            raise FileNotFoundError(f"Missing {train_path} or {test_path}")

        train_frame = normalize_columns(pd.read_csv(train_path))
        test_frame = normalize_columns(pd.read_csv(test_path))
        train_features = make_features(train_frame)
        test_features = make_features(test_frame)
        train_target = pd.to_numeric(train_frame["lab_slump"], errors="raise").to_numpy(
            dtype=float
        )
        test_target = pd.to_numeric(test_frame["lab_slump"], errors="raise").to_numpy(
            dtype=float
        )

        fitted_models = {}
        group_results = []

        for model_name, estimator in candidate_models().items():
            pipeline = make_pipeline(estimator, train_features)
            pipeline.fit(train_features, train_target)
            prediction = pipeline.predict(test_features)

            mae = mean_absolute_error(test_target, prediction)
            rmse = mean_squared_error(test_target, prediction) ** 0.5
            r2 = r2_score(test_target, prediction)
            within_10 = float(np.mean(np.abs(prediction - test_target) <= 10.0))
            within_20 = float(np.mean(np.abs(prediction - test_target) <= 20.0))

            result = {
                "group": group,
                "model": model_name,
                "samples": len(test_target),
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "within_10mm": within_10,
                "within_20mm": within_20,
            }
            comparison_rows.append(result)
            group_results.append(result)
            fitted_models[model_name] = (pipeline, prediction)

        best = min(group_results, key=lambda row: (row["mae"], row["rmse"]))
        best_model, best_prediction = fitted_models[best["model"]]
        joblib.dump(best_model, output_dir / f"best_model_{group}.joblib")

        for index, prediction in enumerate(best_prediction):
            prediction_rows.append(
                {
                    "group": group,
                    "docket_no": str(test_frame.iloc[index]["docket_no"]),
                    "actual_slump": float(test_target[index]),
                    "predicted_slump": float(prediction),
                    "absolute_error": float(abs(prediction - test_target[index])),
                    "selected_model": best["model"],
                }
            )

        print(
            f"{group}: best={best['model']} MAE={best['mae']:.3f} "
            f"RMSE={best['rmse']:.3f} R2={best['r2']:.3f}"
        )

    comparison = pd.DataFrame(comparison_rows)
    predictions = pd.DataFrame(prediction_rows)
    comparison.to_csv(
        output_dir / "model_comparison.csv", index=False, encoding="utf-8-sig"
    )
    predictions.to_csv(
        output_dir / "slump_predictions.csv", index=False, encoding="utf-8-sig"
    )

    overall = (
        comparison.groupby("model", as_index=False)
        .apply(
            lambda part: pd.Series(
                {
                    "weighted_mae": np.average(part["mae"], weights=part["samples"]),
                    "weighted_rmse": np.average(part["rmse"], weights=part["samples"]),
                    "mean_r2": part["r2"].mean(),
                    "mean_within_10mm": part["within_10mm"].mean(),
                    "mean_within_20mm": part["within_20mm"].mean(),
                }
            ),
            include_groups=False,
        )
        .reset_index(drop=True)
        .sort_values(["weighted_mae", "weighted_rmse"])
    )
    overall.to_csv(
        output_dir / "overall_model_ranking.csv", index=False, encoding="utf-8-sig"
    )
    print("\nOverall ranking:")
    print(overall.to_string(index=False))
    print(f"\nOutputs: {output_dir.resolve()}")


def predict(input_csv: Path, group: str, model_dir: Path, output_csv: Path) -> None:
    model_path = model_dir / f"best_model_{group}.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Train the model first: {model_path}")
    frame = normalize_columns(pd.read_csv(input_csv))
    features = make_features(frame)
    model = joblib.load(model_path)
    prediction = model.predict(features)
    result = frame.copy()
    result["predicted_lab_slump"] = prediction
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"Predicted {len(result)} rows: {output_csv.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tabular concrete slump prediction")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--data-dir", required=True, type=Path)
    train_parser.add_argument("--output-dir", required=True, type=Path)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--input", required=True, type=Path)
    predict_parser.add_argument("--group", required=True, choices=GROUPS)
    predict_parser.add_argument("--model-dir", required=True, type=Path)
    predict_parser.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()
    if args.command == "train":
        train(args.data_dir, args.output_dir)
    else:
        predict(args.input, args.group, args.model_dir, args.output)


if __name__ == "__main__":
    main()
