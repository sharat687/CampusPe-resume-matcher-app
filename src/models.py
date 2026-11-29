"""Trains the candidate models and picks the best one.

Four regressors (Ridge baseline, Random Forest, XGBoost or sklearn's
GradientBoosting if xgboost isn't installed, and SVR), each wrapped in a
StandardScaler pipeline and tuned with a small random or grid search.

NOTE: the README says the shipped model is HistGradientBoosting. Nothing in
this file trains one.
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

# xgboost is optional (it's commented out in requirements.txt). Without it we
# use sklearn's GradientBoostingRegressor instead.
try:
    import xgboost as xgb
    _HAS_XGBOOST = True
except ImportError:
    _HAS_XGBOOST = False


def _compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE. Done by hand because `squared=False` was removed in newer sklearn."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def train_baseline(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    baseline_type: str = "auto",
) -> Pipeline:
    """Fit the linear baseline: Ridge for scores, LogisticRegression for class labels.

    NOTE: in "auto" mode sklearn's type_of_target decides. It calls a float array
    "multiclass" when every value happens to be a whole number (e.g. 72.0, 55.0).
    If the dataset is ever regenerated with integer scores, the baseline silently
    becomes a ~100-class classifier and the regression metrics stop meaning much.
    Pass baseline_type="ridge" to be safe.

    Args:
        X_train: Feature matrix.
        y_train: 0-100 scores or 0/1/2 labels.
        baseline_type: "auto", "ridge" or "logistic".

    Returns:
        Fitted StandardScaler + model pipeline.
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
    """Fit a Random Forest, optionally tuned with RandomizedSearchCV.

    The scaler in front does nothing for a tree model. It's there so every
    model has the same pipeline shape.

    Args:
        X_train: Training features.
        y_train: Training scores.
        tune_hyperparameters: Run the random search (8 samples x 3 folds by default).
        cv: Folds for the search.
        n_iter: Parameter combinations to try.
        random_state: Seed.

    Returns:
        The best pipeline, refit on all of X_train.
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
    """Fit XGBoost, or sklearn's GradientBoostingRegressor when xgboost is missing.

    The two have slightly different search spaces (no colsample_bytree for sklearn).

    Returns:
        The best pipeline, refit on all of X_train.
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
    """Fit an SVR with a full grid search over C, epsilon and kernel.

    Scaling matters here, unlike for the tree models. Note that epsilon is in
    score units (0-100), so 0.05-0.2 is a very tight tube.

    Returns:
        The best pipeline, refit on all of X_train.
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
    """Train the four models, score them on the validation set, and run k-fold CV.

    NOTE: the CV numbers are optimistic. Each model's hyperparameters were already
    tuned on this same X_train, so CV here doesn't see truly unseen data. Use the
    validation metrics to compare models.
    NOTE: this is slow. Every tuned model is refit cv x 2 more times (RMSE and R²
    are separate cross_val_score calls).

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
        y_val_pred = pipeline.predict(X_val)
        val_mae = float(mean_absolute_error(y_val, y_val_pred))
        val_rmse = _compute_rmse(np.asarray(y_val), np.asarray(y_val_pred))
        val_r2 = float(r2_score(y_val, y_val_pred))

        # If CV fails for one model, record NaNs and keep going.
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
    """Pick the model with the best validation score.

    Args:
        comparison_results: Output of compare_models().
        metric: "r2" (higher wins), or "rmse" / "mae" (lower wins).

    Returns:
        (name, pipeline)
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
