"""Machine learning models for candidate-job suitability regression and ranking.

Implements model training pipelines with feature scaling, hyperparameter optimization,
cross-validation, model comparison, and fallback mechanisms for optional dependencies.
"""

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.utils.multiclass import type_of_target

# Optional XGBoost import with safe fallback to GradientBoostingRegressor
try:
    import xgboost as xgb
    _HAS_XGBOOST = True
except ImportError:
    _HAS_XGBOOST = False


def _compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error compatible with older and newer scikit-learn versions."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def train_baseline(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    baseline_type: str = "auto",
) -> Pipeline:
    """Train baseline linear model with standard feature scaling.

    Automatically selects Ridge regression for continuous suitability targets (0-100)
    or LogisticRegression for discrete classification targets (0, 1, 2).

    Args:
        X_train: Feature matrix.
        y_train: Target suitability scores or category labels.
        baseline_type: 'auto', 'ridge', or 'logistic'. Defaults to 'auto'.

    Returns:
        Fitted scikit-learn Pipeline with StandardScaler and baseline model.
    """
    target_type = type_of_target(y_train)

    if baseline_type == "logistic" or (baseline_type == "auto" and target_type in ("binary", "multiclass")):
        model = LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=42,
            solver="lbfgs"
        )
    else:
        # Default to Ridge linear regression for continuous suitability scoring
        model = Ridge(alpha=1.0, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    return pipeline


def train_random_forest(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    tune_hyperparameters: bool = True,
    cv: int = 3,
    n_iter: int = 8,
    random_state: int = 42,
) -> Pipeline:
    """Train Random Forest Regressor with optional randomized hyperparameter search.

    Tunes tree depth, split criteria, and number of estimators to optimize fit.

    Args:
        X_train: Training feature matrix.
        y_train: Training target scores.
        tune_hyperparameters: Whether to run RandomizedSearchCV tuning.
        cv: Number of cross-validation folds for hyperparameter tuning.
        n_iter: Number of parameter combinations to sample.
        random_state: Seed for reproducibility.

    Returns:
        Fitted scikit-learn Pipeline containing StandardScaler and best RandomForestRegressor.
    """
    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(random_state=random_state, n_jobs=-1))
    ])

    if not tune_hyperparameters:
        base_pipeline.fit(X_train, y_train)
        return base_pipeline

    param_distributions = {
        "rf__n_estimators": [50, 100, 150],
        "rf__max_depth": [None, 8, 12, 16],
        "rf__min_samples_split": [2, 5, 8],
        "rf__min_samples_leaf": [1, 2, 4],
        "rf__max_features": ["sqrt", "log2", 0.8]
    }

    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_mean_squared_error",
        random_state=random_state,
        n_jobs=-1,
        verbose=0
    )

    search.fit(X_train, y_train)
    return search.best_estimator_


def train_xgboost(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    tune_hyperparameters: bool = True,
    cv: int = 3,
    n_iter: int = 8,
    random_state: int = 42,
) -> Pipeline:
    """Train XGBoost Regressor (or GradientBoostingRegressor if xgboost is unavailable).

    Args:
        X_train: Training feature matrix.
        y_train: Training target scores.
        tune_hyperparameters: Whether to run hyperparameter tuning.
        cv: Number of cross-validation folds.
        n_iter: Number of parameter combinations to sample.
        random_state: Seed for reproducibility.

    Returns:
        Fitted scikit-learn Pipeline containing StandardScaler and gradient boosted regressor.
    """
    if _HAS_XGBOOST:
        regressor = xgb.XGBRegressor(
            random_state=random_state,
            objective="reg:squarederror",
            n_jobs=-1,
            verbosity=0
        )
        param_distributions = {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 5, 7],
            "model__learning_rate": [0.03, 0.08, 0.15],
            "model__subsample": [0.7, 0.9, 1.0],
            "model__colsample_bytree": [0.7, 0.9, 1.0]
        }
    else:
        # Fallback to scikit-learn GradientBoostingRegressor
        regressor = GradientBoostingRegressor(random_state=random_state)
        param_distributions = {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 6],
            "model__learning_rate": [0.03, 0.08, 0.15],
            "model__subsample": [0.7, 0.9, 1.0]
        }

    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", regressor)
    ])

    if not tune_hyperparameters:
        base_pipeline.fit(X_train, y_train)
        return base_pipeline

    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_mean_squared_error",
        random_state=random_state,
        n_jobs=-1,
        verbose=0
    )

    search.fit(X_train, y_train)
    return search.best_estimator_


def train_svr(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    tune_hyperparameters: bool = True,
    cv: int = 3,
) -> Pipeline:
    """Train Support Vector Regressor (SVR) with standardized features and grid search.

    Args:
        X_train: Training feature matrix.
        y_train: Training target scores.
        tune_hyperparameters: Whether to run GridSearchCV tuning.
        cv: Number of cross-validation folds.

    Returns:
        Fitted scikit-learn Pipeline containing StandardScaler and SVR.
    """
    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svr", SVR())
    ])

    if not tune_hyperparameters:
        base_pipeline.fit(X_train, y_train)
        return base_pipeline

    param_grid = {
        "svr__C": [0.5, 1.0, 5.0, 10.0],
        "svr__epsilon": [0.05, 0.1, 0.2],
        "svr__kernel": ["rbf", "linear"]
    }

    search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=0
    )

    search.fit(X_train, y_train)
    return search.best_estimator_


def compare_models(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    X_val: Union[pd.DataFrame, np.ndarray],
    y_val: Union[pd.Series, np.ndarray],
    cv: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """Train all candidate models, evaluate on validation split, and perform cross-validation.

    Trains:
    1. Baseline (Ridge / Logistic Regression)
    2. Random Forest Regressor
    3. XGBoost / Gradient Boosting Regressor
    4. Support Vector Regressor (SVR)

    Args:
        X_train: Training features.
        y_train: Training target labels or scores.
        X_val: Validation features.
        y_val: Validation target labels or scores.
        cv: Number of CV folds on training data.

    Returns:
        Dictionary mapping model names to their pipeline, validation metrics, and CV metrics.
    """
    trained_models: Dict[str, Pipeline] = {
        "Baseline": train_baseline(X_train, y_train),
        "Random Forest": train_random_forest(X_train, y_train, tune_hyperparameters=True),
        "XGBoost" if _HAS_XGBOOST else "Gradient Boosting": train_xgboost(X_train, y_train, tune_hyperparameters=True),
        "SVR": train_svr(X_train, y_train, tune_hyperparameters=True),
    }

    results: Dict[str, Dict[str, Any]] = {}

    for name, pipeline in trained_models.items():
        # Validation set evaluation
        y_val_pred = pipeline.predict(X_val)
        val_mae = float(mean_absolute_error(y_val, y_val_pred))
        val_rmse = _compute_rmse(np.asarray(y_val), np.asarray(y_val_pred))
        val_r2 = float(r2_score(y_val, y_val_pred))

        # K-fold Cross-validation on training partition
        try:
            cv_rmse_scores = np.sqrt(
                -cross_val_score(
                    pipeline, X_train, y_train, cv=cv, scoring="neg_mean_squared_error"
                )
            )
            cv_r2_scores = cross_val_score(
                pipeline, X_train, y_train, cv=cv, scoring="r2"
            )
            cv_metrics = {
                "cv_rmse_mean": float(np.mean(cv_rmse_scores)),
                "cv_rmse_std": float(np.std(cv_rmse_scores)),
                "cv_r2_mean": float(np.mean(cv_r2_scores)),
                "cv_r2_std": float(np.std(cv_r2_scores)),
            }
        except Exception:
            cv_metrics = {
                "cv_rmse_mean": float("nan"),
                "cv_rmse_std": float("nan"),
                "cv_r2_mean": float("nan"),
                "cv_r2_std": float("nan"),
            }

        results[name] = {
            "model": pipeline,
            "val_metrics": {
                "mae": val_mae,
                "rmse": val_rmse,
                "r2": val_r2,
            },
            "cv_metrics": cv_metrics,
        }

    return results


def get_best_model(
    comparison_results: Dict[str, Dict[str, Any]],
    metric: str = "r2",
) -> Tuple[str, Pipeline]:
    """Identify the optimal model from comparative evaluation results.

    Args:
        comparison_results: Results dictionary generated by `compare_models()`.
        metric: Performance metric to select on ('r2', 'rmse', or 'mae'). Defaults to 'r2'.

    Returns:
        Tuple of (best_model_name, best_model_pipeline).
    """
    if not comparison_results:
        raise ValueError("comparison_results is empty.")

    best_name: Optional[str] = None
    best_pipeline: Optional[Pipeline] = None

    if metric == "r2":
        best_val = -float("inf")
        for name, data in comparison_results.items():
            score = data["val_metrics"].get("r2", -float("inf"))
            if score > best_val:
                best_val = score
                best_name = name
                best_pipeline = data["model"]
    elif metric in ("rmse", "mae"):
        best_val = float("inf")
        for name, data in comparison_results.items():
            score = data["val_metrics"].get(metric, float("inf"))
            if score < best_val:
                best_val = score
                best_name = name
                best_pipeline = data["model"]
    else:
        raise ValueError(f"Unsupported metric: '{metric}'. Choose 'r2', 'rmse', or 'mae'.")

    return str(best_name), best_pipeline
