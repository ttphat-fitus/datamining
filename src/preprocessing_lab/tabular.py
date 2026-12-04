"""Statistical and preprocessing helpers for the NYC Airbnb analysis."""

from __future__ import annotations

import itertools
import warnings
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import (
    MinMaxScaler,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from statsmodels.stats.multitest import multipletests

SEED = 42
AIRBNB_NUMERIC = [
    "latitude",
    "longitude",
    "price",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
]
PREDICTOR_DROP = ["id", "host_id", "name", "host_name", "room_type", "last_review"]


def numeric_distribution_tests(frame: pd.DataFrame) -> pd.DataFrame:
    """Run the distribution test specified by the course for each numeric column."""
    rows = []
    for column in frame.select_dtypes(include=np.number):
        values = frame[column].dropna().to_numpy(dtype=float)
        if values.size < 8 or np.ptp(values) == 0:
            rows.append(
                {"feature": column, "n": values.size, "test": "not applicable", "statistic": np.nan,
                 "p_value": np.nan, "normal_at_0.05": None}
            )
            continue
        if values.size <= 5000:
            result = stats.shapiro(values)
            test_name = "Shapiro-Wilk"
        else:
            result = stats.normaltest(values)
            test_name = "D’Agostino-Pearson"
        rows.append(
            {
                "feature": column,
                "n": values.size,
                "test": test_name,
                "statistic": float(result.statistic),
                "p_value": float(result.pvalue),
                "normal_at_0.05": bool(result.pvalue >= 0.05),
            }
        )
    return pd.DataFrame(rows)


def little_mcar_test(data: pd.DataFrame) -> dict[str, float | int]:
    """Calculate Little's chi-square statistic for a numeric matrix with missing values.

    Means and pairwise-complete covariances are estimated from the observed data.
    This is appropriate only as a documented diagnostic for quantitative data; it
    is not a mechanism test for categorical columns.
    """
    numeric = data.select_dtypes(include=np.number).copy()
    numeric = numeric.loc[:, numeric.isna().any() | numeric.notna().any()]
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.empty or not numeric.isna().any().any():
        raise ValueError("Little’s MCAR test needs numeric columns containing missing values.")

    mean = numeric.mean()
    covariance = numeric.cov().fillna(0.0)
    patterns = numeric.isna().astype("uint8").astype(str).agg("".join, axis=1)
    statistic = 0.0
    observed_dimensions = 0
    for _, index in patterns.groupby(patterns, sort=False).groups.items():
        group = numeric.loc[index]
        observed = group.columns[group.notna().all(axis=0)]
        if len(observed) == 0:
            continue
        delta = (group[observed].mean() - mean[observed]).to_numpy(dtype=float)
        cov = covariance.loc[observed, observed].to_numpy(dtype=float)
        statistic += len(group) * float(delta @ np.linalg.pinv(cov, hermitian=True) @ delta)
        observed_dimensions += len(observed)

    degrees_of_freedom = observed_dimensions - numeric.shape[1]
    if degrees_of_freedom <= 0:
        raise ValueError(
            "Little’s test has no positive degrees of freedom for this missingness pattern."
        )
    return {
        "statistic": float(statistic),
        "degrees_of_freedom": int(degrees_of_freedom),
        "p_value": float(chi2.sf(statistic, degrees_of_freedom)),
        "n_rows": int(len(numeric)),
        "n_numeric_features": int(numeric.shape[1]),
    }


def missingness_associations(
    frame: pd.DataFrame, *, max_rows: int = 15_000, random_state: int = SEED
) -> pd.DataFrame:
    """Compare each missingness indicator with observed numeric/categorical fields."""
    sample = frame.sample(min(max_rows, len(frame)), random_state=random_state).reset_index(drop=True)
    rows: list[dict[str, object]] = []
    missing_targets = [column for column in sample.columns if sample[column].isna().any()]
    for target in missing_targets:
        indicator = sample[target].isna()
        for predictor in sample.columns:
            if predictor == target:
                continue
            pair = pd.DataFrame({"predictor": sample[predictor], "missing": indicator}).dropna()
            if len(pair) < 50 or pair["missing"].nunique() < 2:
                continue
            values = pair["predictor"]
            try:
                if pd.api.types.is_numeric_dtype(values):
                    left = values[~pair["missing"]].astype(float).to_numpy()
                    right = values[pair["missing"]].astype(float).to_numpy()
                    if len(left) < 2 or len(right) < 2:
                        continue
                    result = stats.mannwhitneyu(left, right, alternative="two-sided")
                    test_name = "Mann-Whitney U"
                    effect = float(np.median(right) - np.median(left))
                else:
                    categories = values.astype(str)
                    frequent = categories.value_counts()
                    retained = set(frequent[frequent >= max(20, len(pair) * 0.002)].index)
                    categories = categories.where(categories.isin(retained), "__OTHER__")
                    table = pd.crosstab(categories, pair["missing"])
                    if table.shape[0] < 2:
                        continue
                    result = stats.chi2_contingency(table, correction=False)
                    test_name = "Chi-square"
                    effect = float(result.statistic)
                rows.append(
                    {
                        "missing_feature": target,
                        "predictor": predictor,
                        "test": test_name,
                        "statistic": float(result.statistic),
                        "p_value": float(result.pvalue),
                        "effect_summary": effect,
                        "n": int(len(pair)),
                    }
                )
            except (ValueError, TypeError, np.linalg.LinAlgError):
                continue
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_fdr"] = multipletests(result["p_value"], method="fdr_bh")[1]
        result = result.sort_values(["missing_feature", "p_value_fdr", "p_value"])
    return result.reset_index(drop=True)


def imputation_benchmark(
    frame: pd.DataFrame,
    *,
    numeric_target: str = "reviews_per_month",
    categorical_target: str = "neighbourhood_group",
    repetitions: int = 3,
    mask_fraction: float = 0.10,
    sample_size: int = 10_000,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare numeric imputers on known masked truth and mode on a categorical field."""
    numeric_columns = [column for column in AIRBNB_NUMERIC if column in frame]
    observed = frame.loc[frame[numeric_target].notna(), numeric_columns].dropna()
    if len(observed) > sample_size:
        observed = observed.sample(sample_size, random_state=random_state)
    numeric_rows: list[dict[str, object]] = []
    for repetition in range(repetitions):
        seed = random_state + repetition
        rng = np.random.default_rng(seed)
        truth = observed[numeric_target].to_numpy(dtype=float)
        hidden = rng.choice(len(observed), size=max(1, int(mask_fraction * len(observed))), replace=False)
        masked = observed.copy()
        masked.iloc[hidden, masked.columns.get_loc(numeric_target)] = np.nan
        y_true = truth[hidden]

        for method in ("mean", "median", "mode"):
            candidates = masked[numeric_target].dropna()
            if method == "mean":
                estimate = float(candidates.mean())
            elif method == "median":
                estimate = float(candidates.median())
            else:
                estimate = float(candidates.mode().iloc[0])
            y_pred = np.full(len(hidden), estimate)
            numeric_rows.append(
                {"method": method, "repetition": repetition + 1, "seed": seed,
                 "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))}
            )

        scaler = StandardScaler()
        standardized = scaler.fit_transform(masked)
        target_index = numeric_columns.index(numeric_target)
        for neighbors in (3, 5, 10):
            imputer = KNNImputer(n_neighbors=neighbors, weights="distance")
            recovered = imputer.fit_transform(standardized)[:, target_index]
            y_pred = np.maximum(
                scaler.mean_[target_index] + recovered[hidden] * scaler.scale_[target_index], 0
            )
            numeric_rows.append(
                {"method": f"k-NN (k={neighbors})", "repetition": repetition + 1, "seed": seed,
                 "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))}
            )

        posterior_draws = []
        for draw in range(5):
            mice = IterativeImputer(
                estimator=BayesianRidge(), max_iter=10, random_state=seed + draw,
                tol=1e-3, sample_posterior=True,
            )
            recovered = mice.fit_transform(standardized)[:, target_index]
            posterior_draws.append(
                scaler.mean_[target_index] + recovered[hidden] * scaler.scale_[target_index]
            )
        y_pred = np.maximum(np.mean(posterior_draws, axis=0), 0)
        numeric_rows.append(
            {"method": "MICE", "repetition": repetition + 1, "seed": seed,
             "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))}
        )

    numeric_runs = pd.DataFrame(numeric_rows)
    numeric_summary = (
        numeric_runs.groupby("method")["rmse"]
        .agg(mean_rmse="mean", std_rmse="std", repetitions="count")
        .sort_values("mean_rmse")
        .reset_index()
    )

    category = frame[categorical_target].dropna().astype(str)
    category_rows = []
    for repetition in range(repetitions):
        rng = np.random.default_rng(random_state + repetition)
        hidden = rng.choice(len(category), size=max(1, int(mask_fraction * len(category))), replace=False)
        truth = category.iloc[hidden].to_numpy()
        visible = category.drop(category.index[hidden])
        prediction = visible.mode().iloc[0]
        category_rows.append(
            {"method": "mode", "repetition": repetition + 1,
             "accuracy": float(np.mean(truth == prediction)),
             "baseline_value": prediction}
        )
    category_summary = pd.DataFrame(category_rows)
    return numeric_summary, category_summary


def detect_outliers(
    frame: pd.DataFrame, *, sample_size: int = 10_000, random_state: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare statistical and model-based outlier labels on a fixed training sample."""
    columns = [c for c in ["price", "minimum_nights", "number_of_reviews",
                           "reviews_per_month", "availability_365"] if c in frame]
    data = frame[columns].dropna().sample(
        min(sample_size, len(frame[columns].dropna())), random_state=random_state
    )
    transformed = np.log1p(data.clip(lower=0))
    z = (transformed - transformed.mean()) / transformed.std(ddof=0).replace(0, 1)
    masks: dict[str, np.ndarray] = {}

    q1, q3 = transformed.quantile(0.25), transformed.quantile(0.75)
    iqr = q3 - q1
    masks["IQR"] = ((transformed < q1 - 1.5 * iqr) | (transformed > q3 + 1.5 * iqr)).any(axis=1).to_numpy()
    masks["Z-score (|z|>3)"] = (z.abs() > 3).any(axis=1).to_numpy()

    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.cluster import DBSCAN

    for contamination in (0.01, 0.05, 0.10):
        detector = IsolationForest(contamination=contamination, random_state=random_state, n_estimators=200)
        masks[f"Isolation Forest ({contamination:.0%})"] = detector.fit_predict(z) == -1
    for neighbors in (10, 20, 50):
        detector = LocalOutlierFactor(n_neighbors=neighbors, contamination=0.05, n_jobs=-1)
        masks[f"LOF (n={neighbors})"] = detector.fit_predict(z) == -1
    dbscan = DBSCAN(eps=1.5, min_samples=10, n_jobs=-1)
    masks["DBSCAN (eps=1.5)"] = dbscan.fit_predict(z) == -1

    labels = pd.DataFrame(masks, index=data.index)
    rate_rows = [
        {"method": method, "detected_count": int(mask.sum()), "detection_rate": float(mask.mean())}
        for method, mask in masks.items()
    ]
    rates = pd.DataFrame(rate_rows).sort_values("detection_rate", ascending=False)
    overlap = pd.DataFrame(index=labels.columns, columns=labels.columns, dtype=float)
    for left, right in itertools.product(labels.columns, repeat=2):
        a, b = labels[left].to_numpy(bool), labels[right].to_numpy(bool)
        union = np.logical_or(a, b).sum()
        overlap.loc[left, right] = np.logical_and(a, b).sum() / union if union else 1.0

    impacts = []
    for method in labels.columns:
        keep = ~labels[method].to_numpy(bool)
        for column in columns:
            before = data[column].to_numpy(dtype=float)
            after = data[column].to_numpy(dtype=float)[keep]
            result = stats.ks_2samp(before, after)
            impacts.append(
                {"method": method, "feature": column, "ks_statistic": float(result.statistic),
                 "p_value": float(result.pvalue), "median_shift": float(np.median(after)-np.median(before)),
                 "retained_fraction": float(keep.mean())}
            )
    return rates.reset_index(drop=True), overlap, pd.DataFrame(impacts)


def scaling_comparison(
    frame: pd.DataFrame, *, target: str = "room_type", random_state: int = SEED
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Fit five scaling choices on training data and compare within-class variance."""
    columns = [c for c in AIRBNB_NUMERIC if c in frame]
    numeric = frame[columns].copy()
    numeric = numeric.fillna(numeric.median())
    methods: dict[str, Callable[[], object]] = {
        "Min-Max [0,1]": MinMaxScaler,
        "Z-score": StandardScaler,
        "Robust": RobustScaler,
        "Quantile uniform": lambda: QuantileTransformer(
            n_quantiles=min(1000, len(numeric)), output_distribution="uniform", random_state=random_state
        ),
        "Quantile normal": lambda: QuantileTransformer(
            n_quantiles=min(1000, len(numeric)), output_distribution="normal", random_state=random_state
        ),
    }
    outputs: dict[str, pd.DataFrame] = {}
    rows = []
    labels = frame[target].astype(str).to_numpy()
    for name, factory in methods.items():
        values = factory().fit_transform(numeric)
        result_frame = pd.DataFrame(values, columns=columns, index=frame.index)
        outputs[name] = result_frame
        p_values = []
        for feature_index, feature in enumerate(columns):
            groups = [
                result_frame.loc[frame[target].astype(str) == label, feature].to_numpy()
                for label in sorted(np.unique(labels))
            ]
            groups = [group for group in groups if len(group) >= 2]
            if len(groups) >= 2:
                p_values.append(float(stats.levene(*groups, center="median").pvalue))
        rows.append(
            {"scaler": name, "median_within_class_variance": float(result_frame.var().median()),
             "features_with_Levene_p<0.05": int(np.sum(np.array(p_values) < 0.05)),
             "features_tested": len(p_values), "median_Levene_p": float(np.median(p_values))}
        )
    return outputs, pd.DataFrame(rows)


def encoding_comparison(
    frame: pd.DataFrame, *, sample_size: int = 5_000, random_state: int = SEED
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compare five categorical encodings and calculate bounded-sample VIF summaries."""
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

    categorical = ["neighbourhood_group", "neighbourhood"]
    working = frame[categorical + ["room_type"]].dropna().sample(
        min(sample_size, len(frame)), random_state=random_state
    )
    X = working[categorical].astype(str)
    y = working["room_type"].astype(str)
    high_cardinality = [column for column in categorical if X[column].nunique() > 20]
    matrices: dict[str, pd.DataFrame] = {}

    ohe = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    ohe_values = ohe.fit_transform(X)
    matrices["One-hot"] = pd.DataFrame(ohe_values, index=X.index, columns=ohe.get_feature_names_out())

    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    matrices["Ordinal"] = pd.DataFrame(
        ordinal.fit_transform(X), index=X.index, columns=[f"{c}_ordinal" for c in categorical]
    )

    target_encoder = TargetEncoder(target_type="multiclass", cv=5, smooth="auto")
    target_values = target_encoder.fit_transform(X, y)
    target_names = [f"te_{column}_{index}" for column in categorical for index in range(target_values.shape[1] // len(categorical))]
    matrices["Cross-fitted target"] = pd.DataFrame(target_values, index=X.index, columns=target_names)

    frequency = pd.DataFrame(index=X.index)
    for column in categorical:
        frequencies = X[column].value_counts(normalize=True)
        frequency[f"{column}_frequency"] = X[column].map(frequencies).fillna(0.0)
    matrices["Frequency"] = frequency

    binary = pd.DataFrame(index=X.index)
    for column in high_cardinality:
        categories = sorted(X[column].unique())
        codes = {category: index + 1 for index, category in enumerate(categories)}
        width = int(np.ceil(np.log2(len(categories) + 1)))
        values = X[column].map(codes).fillna(0).astype(int).to_numpy()
        for bit in range(width):
            binary[f"{column}_bit_{bit}"] = (values >> bit) & 1
    matrices["Binary (high-cardinality)"] = binary

    summaries = []
    vif_rows = []
    for name, matrix in matrices.items():
        values = matrix.to_numpy(dtype=float)
        if values.shape[1]:
            full_sample_std = np.nanstd(values, axis=0)
            finite_columns = np.isfinite(values).all(axis=0) & np.isfinite(full_sample_std)
            values = values[:, finite_columns & (full_sample_std > 1e-12)]
        if values.shape[1] > 250:
            values = values[:, :250]
        if len(values) > 2_000:
            values = values[np.random.default_rng(random_state).choice(len(values), 2_000, replace=False)]
        # Rare one-hot categories can disappear in the bounded VIF sample even if
        # they occur in the full encoding matrix, so filter constants again here.
        if values.shape[1]:
            sample_std = np.nanstd(values, axis=0)
            finite_columns = np.isfinite(values).all(axis=0) & np.isfinite(sample_std)
            values = values[:, finite_columns & (sample_std > 1e-12)]
        rank = int(values.shape[1])
        if values.shape[1] > 1:
            standardized = (values - values.mean(axis=0)) / np.maximum(values.std(axis=0), 1e-12)
            correlation = np.corrcoef(standardized, rowvar=False)
            correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
            np.fill_diagonal(correlation, 1.0)
            rank = int(np.linalg.matrix_rank(correlation))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                calculated = np.diag(np.linalg.pinv(correlation, hermitian=True)).tolist()
                if rank < correlation.shape[0]:
                    calculated = [np.inf] * len(calculated)
        else:
            calculated = []
        summaries.append(
            {"encoding": name, "dimensions": int(matrix.shape[1]),
             "vif_dimensions_sampled": int(values.shape[1]),
             "vif_rank_deficient": bool(values.shape[1] > 1 and rank < values.shape[1]),
             "median_vif": float(np.median(calculated)) if calculated else np.nan,
             "max_vif": float(np.max(calculated)) if calculated else np.nan}
        )
        vif_rows.extend({"encoding": name, "vif": value} for value in calculated)
    return pd.DataFrame(summaries), matrices
