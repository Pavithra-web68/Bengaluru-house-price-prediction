
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from house_price_utils import clean_data


# --------------------------------------------------
# 1. FILE PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Bengaluru_House_Data.csv"
MODEL_PATH = BASE_DIR / "house_price_model.joblib"

FEATURES = [
    "location",
    "area_type",
    "total_sqft",
    "bath",
    "bhk",
]

TARGET = "price"


def main():

    # --------------------------------------------------
    # 2. LOAD DATASET
    # --------------------------------------------------

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print("Loading dataset...")

    raw_df = pd.read_csv(DATA_PATH)

    print("Original dataset shape:", raw_df.shape)

    # --------------------------------------------------
    # 3. CLEAN DATASET
    # --------------------------------------------------

    df = clean_data(raw_df)

    print("Cleaned dataset shape:", df.shape)

    if len(df) < 20:
        raise ValueError("Too few valid rows after cleaning.")

    # --------------------------------------------------
    # 4. PRICE PER SQUARE FOOT INVESTIGATION
    # --------------------------------------------------

    print("\nPrice per square foot investigation")
    print("-----------------------------------")

    diagnostic_df = df.copy()

    diagnostic_df["price_per_sqft"] = (
        diagnostic_df["price"] * 100000
        / diagnostic_df["total_sqft"]
    )

    print("\nPrice per sqft statistics:")

    print(
        diagnostic_df["price_per_sqft"]
        .describe(
            percentiles=[
                0.25, 0.50, 0.75,
                0.90, 0.95, 0.99
            ]
        )
        .round(2)
        .to_string()
    )

    print("\nPrice per sqft by area type:")
    print("----------------------------")

    area_price_analysis = (
        diagnostic_df
        .groupby("area_type")["price_per_sqft"]
        .agg(["count", "median", "mean", "max"])
        .round(2)
    )

    print(area_price_analysis.to_string())

    # --------------------------------------------------
    # 5. OVERALL IQR OUTLIER INVESTIGATION
    # --------------------------------------------------

    q1 = diagnostic_df["price_per_sqft"].quantile(0.25)
    q3 = diagnostic_df["price_per_sqft"].quantile(0.75)

    iqr = q3 - q1

    upper_limit = q3 + 1.5 * iqr

    suspicious_records = diagnostic_df[
        diagnostic_df["price_per_sqft"] > upper_limit
    ]

    print("\nPossible high price per sqft outliers")
    print("--------------------------------------")

    print(f"Q1: {q1:.2f}")
    print(f"Q3: {q3:.2f}")
    print(f"Upper IQR limit: {upper_limit:.2f}")
    print(f"Possible outlier count: {len(suspicious_records)}")

    print(
        suspicious_records[
            [
                "location",
                "area_type",
                "total_sqft",
                "bhk",
                "price",
                "price_per_sqft",
            ]
        ]
        .sort_values("price_per_sqft", ascending=False)
        .head(15)
        .round(2)
        .to_string()
    )

    # --------------------------------------------------
    # 6. OUTLIER INVESTIGATION BY AREA TYPE
    # --------------------------------------------------

    print("\nOutlier investigation by area type")
    print("-----------------------------------")

    outlier_rows = []

    for area_type, group in diagnostic_df.groupby("area_type"):

        q1 = group["price_per_sqft"].quantile(0.25)
        q3 = group["price_per_sqft"].quantile(0.75)

        iqr = q3 - q1

        upper_limit = q3 + 1.5 * iqr

        outlier_count = (
            group["price_per_sqft"] > upper_limit
        ).sum()

        outlier_rows.append({
            "area_type": area_type,
            "Q1": q1,
            "Q3": q3,
            "Upper Limit": upper_limit,
            "Outlier Count": outlier_count,
            "Total Records": len(group),
        })

    area_outlier_analysis = (
        pd.DataFrame(outlier_rows)
        .set_index("area_type")
    )

    print(area_outlier_analysis.round(2).to_string())

    # --------------------------------------------------
    # 7. SEPARATE FEATURES AND TARGET
    # --------------------------------------------------

    X = df[FEATURES]
    y = df[TARGET]

    # --------------------------------------------------
    # 8. TRAIN-TEST SPLIT
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # --------------------------------------------------
    # 9. PREPROCESSING
    # --------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10
                ),
                ["location", "area_type"],
            ),
            (
                "numerical",
                "passthrough",
                ["total_sqft", "bath", "bhk"],
            ),
        ]
    )

    # --------------------------------------------------
    # 10. CREATE RANDOM FOREST PIPELINE
    # --------------------------------------------------

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    random_state=42,
                    n_jobs=1
                ),
            ),
        ]
    )

    # --------------------------------------------------
    # 11. BASELINE MODEL
    # --------------------------------------------------

    print("\nBaseline model comparison")
    print("------------------------")

    baseline = DummyRegressor(strategy="mean")

    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions
    )

    baseline_r2 = r2_score(
        y_test,
        baseline_predictions
    )

    print(f"Baseline MAE: {baseline_mae:.2f} lakhs")
    print(f"Baseline R²: {baseline_r2:.3f}")

    # --------------------------------------------------
    # 12. HYPERPARAMETER TUNING
    # --------------------------------------------------

    print("\nStarting Random Forest hyperparameter tuning...")
    print("This may take a few minutes.")

    param_distributions = {
        "regressor__n_estimators": [
            100, 150, 200, 300
        ],

        "regressor__max_depth": [
            None, 10, 20, 30
        ],

        "regressor__min_samples_split": [
            2, 5, 10
        ],

        "regressor__min_samples_leaf": [
            1, 2, 4
        ],

        "regressor__max_features": [
            1.0, "sqrt", 0.7
        ],
    }

    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=12,
        scoring="neg_mean_absolute_error",
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    random_search.fit(X_train, y_train)

    model = random_search.best_estimator_

    print("\nHyperparameter tuning completed!")

    print("\nBest hyperparameters:")
    print("---------------------")

    for parameter, value in random_search.best_params_.items():
        print(f"{parameter}: {value}")

    best_cv_mae = -random_search.best_score_

    print(
        f"\nBest cross-validation MAE: {best_cv_mae:.2f} lakhs"
    )

    # --------------------------------------------------
    # 13. FEATURE IMPORTANCE
    # --------------------------------------------------

    print("\nFeature importance analysis")
    print("----------------------------")

    feature_names = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importance_values = (
        model.named_steps["regressor"]
        .feature_importances_
    )

    feature_importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )

    print(
        feature_importance.head(15)
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # 14. PREDICTIONS USING TUNED MODEL
    # --------------------------------------------------

    predictions = model.predict(X_test)

    # --------------------------------------------------
    # 15. RESIDUAL ANALYSIS
    # --------------------------------------------------

    print("\nResidual analysis")
    print("-----------------")

    residual_analysis = pd.DataFrame(
        {
            "Actual Price": y_test,
            "Predicted Price": predictions,
        },
        index=y_test.index
    )

    # Residual = Actual - Predicted

    residual_analysis["Residual"] = (
        residual_analysis["Actual Price"]
        - residual_analysis["Predicted Price"]
    )

    residual_analysis["Absolute Residual"] = (
        residual_analysis["Residual"].abs()
    )

    print("\nResidual statistics:")

    print(
        residual_analysis["Residual"]
        .describe()
        .round(2)
        .to_string()
    )

    # Count underestimations and overestimations

    underestimations = (
        residual_analysis["Residual"] > 0
    ).sum()

    overestimations = (
        residual_analysis["Residual"] < 0
    ).sum()

    perfect_predictions = (
        residual_analysis["Residual"] == 0
    ).sum()

    print("\nPrediction direction:")
    print(f"Underestimations: {underestimations}")
    print(f"Overestimations: {overestimations}")
    print(f"Exact predictions: {perfect_predictions}")

    print(
        "\nAverage residual:",
        round(residual_analysis["Residual"].mean(), 2),
        "lakhs"
    )

    # Group predictions by predicted price

    residual_analysis["Predicted Price Range"] = pd.cut(
        residual_analysis["Predicted Price"],
        bins=[
            0, 50, 100, 200, 500, 1000,
            float("inf")
        ],
        labels=[
            "Below 50",
            "50-100",
            "100-200",
            "200-500",
            "500-1000",
            "Above 1000",
        ]
    )

    print("\nResiduals by predicted price range:")
    print("------------------------------------")

    residual_by_price = (
        residual_analysis
        .groupby(
            "Predicted Price Range",
            observed=False
        )
        .agg(
            Count=("Residual", "count"),
            Average_Residual=("Residual", "mean"),
            Average_Absolute_Error=("Absolute Residual", "mean")
        )
        .round(2)
    )

    print(residual_by_price.to_string())

    # --------------------------------------------------
    # 16. RESIDUAL GRAPH 1
    # --------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.scatter(
        residual_analysis["Predicted Price"],
        residual_analysis["Residual"],
        alpha=0.4
    )

    plt.axhline(y=0, linestyle="--")

    plt.xlabel("Predicted Price (lakhs)")
    plt.ylabel("Residual (lakhs)")
    plt.title("Residuals vs Predicted Prices")

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "residuals_vs_predicted.png",
        dpi=150
    )

    plt.show()
    plt.close()

    # --------------------------------------------------
    # 17. RESIDUAL GRAPH 2
    # --------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.hist(
        residual_analysis["Residual"],
        bins=50,
        edgecolor="black"
    )

    plt.axvline(x=0, linestyle="--")

    plt.xlabel("Residual (lakhs)")
    plt.ylabel("Number of Properties")
    plt.title("Distribution of Residuals")

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "residual_distribution.png",
        dpi=150
    )

    plt.show()
    plt.close()

    print("\nResidual analysis graphs saved successfully.")

    # --------------------------------------------------
    # 18. MODEL COMPARISON
    # --------------------------------------------------

    print("\nModel comparison")
    print("----------------")

    tuned_mae = mean_absolute_error(
        y_test,
        predictions
    )

    tuned_r2 = r2_score(
        y_test,
        predictions
    )

    print(f"Baseline MAE: {baseline_mae:.2f} lakhs")
    print(f"Tuned Random Forest MAE: {tuned_mae:.2f} lakhs")

    print(f"Baseline R²: {baseline_r2:.3f}")
    print(f"Tuned Random Forest R²: {tuned_r2:.3f}")

    improvement = (
        (baseline_mae - tuned_mae)
        / baseline_mae
    ) * 100

    print(
        f"MAE reduction compared with baseline: "
        f"{improvement:.2f}%"
    )

    # --------------------------------------------------
    # 19. PREDICTION ERROR ANALYSIS
    # --------------------------------------------------

    errors = y_test - predictions

    print("\nPrediction error analysis")
    print("-------------------------")

    print(f"Average actual price: {y_test.mean():.2f} lakhs")
    print(f"Average predicted price: {predictions.mean():.2f} lakhs")
    print(f"Average error: {errors.mean():.2f} lakhs")
    print(f"Largest absolute error: {abs(errors).max():.2f} lakhs")

    error_analysis = X_test.copy()

    error_analysis["Actual Price"] = y_test
    error_analysis["Predicted Price"] = predictions

    error_analysis["Absolute Error"] = (
        error_analysis["Actual Price"]
        - error_analysis["Predicted Price"]
    ).abs()

    # --------------------------------------------------
    # 20. TOP 10 LARGEST PREDICTION ERRORS
    # --------------------------------------------------

    print("\nTop 10 largest prediction errors")
    print("---------------------------------")

    print(
        error_analysis
        .sort_values("Absolute Error", ascending=False)
        .head(10)
        .to_string()
    )

    # --------------------------------------------------
    # 21. ERROR BY AREA TYPE
    # --------------------------------------------------

    print("\nPrediction error by area type")
    print("------------------------------")

    area_type_errors = (
        error_analysis
        .groupby("area_type")["Absolute Error"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

    print(area_type_errors.to_string())

    # --------------------------------------------------
    # 22. ERROR BY PROPERTY SIZE
    # --------------------------------------------------

    error_analysis["size_range"] = pd.cut(
        error_analysis["total_sqft"],
        bins=[
            0, 500, 1000, 1500,
            2000, 3000, 5000, 10000
        ],
        labels=[
            "Below 500",
            "500-1000",
            "1000-1500",
            "1500-2000",
            "2000-3000",
            "3000-5000",
            "5000-10000",
        ]
    )

    print("\nPrediction error by property size")
    print("---------------------------------")

    size_errors = (
        error_analysis
        .groupby("size_range", observed=False)["Absolute Error"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

    print(size_errors.to_string())

    # --------------------------------------------------
    # 23. PERCENTAGE ERROR ANALYSIS
    # --------------------------------------------------

    error_analysis["Percentage Error"] = (
        error_analysis["Absolute Error"]
        / error_analysis["Actual Price"].abs()
    ) * 100

    print("\nPercentage error by property size")
    print("---------------------------------")

    percentage_errors = (
        error_analysis
        .groupby("size_range", observed=False)["Percentage Error"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

    print(percentage_errors.to_string())

    # --------------------------------------------------
    # 24. TOP 10 PERCENTAGE ERRORS
    # --------------------------------------------------

    print("\nTop 10 percentage errors")
    print("-------------------------")

    top_percentage_errors = (
        error_analysis
        .sort_values("Percentage Error", ascending=False)
        .head(10)
    )

    print(
        top_percentage_errors[
            [
                "location",
                "area_type",
                "total_sqft",
                "bhk",
                "Actual Price",
                "Predicted Price",
                "Percentage Error",
            ]
        ]
        .round(2)
        .to_string()
    )

    # --------------------------------------------------
    # 25. INSPECT ORIGINAL CSV RECORDS
    # --------------------------------------------------

    print("\nOriginal dataset records for top 10 percentage errors")
    print("------------------------------------------------------")

    top_error_indices = top_percentage_errors.index

    original_records = raw_df.loc[top_error_indices]

    print(original_records.to_string())

    # --------------------------------------------------
    # 26. ACTUAL AND PREDICTED PRICE PER SQFT
    # --------------------------------------------------

    print("\nPrice per square foot for top 10 errors")
    print("----------------------------------------")

    price_analysis = top_percentage_errors.copy()

    price_analysis["Actual Price per Sqft"] = (
        price_analysis["Actual Price"] * 100000
        / price_analysis["total_sqft"]
    )

    price_analysis["Predicted Price per Sqft"] = (
        price_analysis["Predicted Price"] * 100000
        / price_analysis["total_sqft"]
    )

    print(
        price_analysis[
            [
                "location",
                "area_type",
                "total_sqft",
                "Actual Price per Sqft",
                "Predicted Price per Sqft",
            ]
        ]
        .round(2)
        .to_string()
    )

    # --------------------------------------------------
    # 27. SAVE TUNED MODEL
    # --------------------------------------------------

    bundle = {
        "model": model,
        "locations": sorted(
            df["location"].unique().tolist()
        ),
        "area_types": sorted(
            df["area_type"].unique().tolist()
        ),
        "features": FEATURES,
        "target_unit": "lakhs",
    }

    joblib.dump(bundle, MODEL_PATH, compress=3)

    print(f"\nTuned model saved to: {MODEL_PATH}")

    # --------------------------------------------------
    # 28. EXAMPLE PREDICTION
    # --------------------------------------------------

    example = pd.DataFrame(
        [
            {
                "location": "Other",
                "area_type": "Super built-up  Area",
                "total_sqft": 1200,
                "bath": 2,
                "bhk": 2,
            }
        ]
    )

    example_prediction = model.predict(example)[0]

    print(
        f"\nExample predicted price: "
        f"₹{example_prediction:.2f} lakhs"
    )


if __name__ == "__main__":
    main()
