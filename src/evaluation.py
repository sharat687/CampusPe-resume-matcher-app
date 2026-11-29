"""Metrics, plots and error analysis for the trained models.

Regression metrics (MAE, RMSE, R²), 3-class accuracy after bucketing the
scores, five PNG plots, and a rule-of-thumb guess at why the worst
predictions went wrong.
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")  # Non-interactive rendering backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

CLASS_NAMES = ["Unsuitable", "Partially Suitable", "Suitable"]


def _determine_thresholds(y_values: np.ndarray) -> Tuple[float, float]:
    """Pick bucket cut-offs depending on whether scores are 0-1 or 0-100.

    NOTE: 40/70 is not what the rest of the project uses. predict.py and the
    dataset generator both use 30/60, so the "3-class accuracy" in train.py's
    report measures different buckets from the labels users see.
    NOTE: the 0-1 check looks at the max of whatever array it's given, so a test
    batch where every score happens to be <= 1.5 gets the wrong scale.

    Returns:
        (unsuitable_below, suitable_from)
    """
    max_val = float(np.nanmax(y_values)) if len(y_values) > 0 else 100.0
    if max_val <= 1.5:
        return 0.40, 0.70  # scores look like 0-1
    return 40.0, 70.0      # scores look like 0-100


def score_to_category(score: float, thresholds: Tuple[float, float]) -> str:
    """Turn a score into one of the three labels. NaN counts as Unsuitable."""
    if np.isnan(score):
        return "Unsuitable"

    unsuitable_max, suitable_min = thresholds
    if score < unsuitable_max:
        return "Unsuitable"
    elif score < suitable_min:
        return "Partially Suitable"
    else:
        return "Suitable"


def classification_report_custom(
    y_true_scores: Union[List[float], np.ndarray, pd.Series],
    y_pred_scores: Union[List[float], np.ndarray, pd.Series],
    thresholds: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Bucket true and predicted scores into labels, then compute classification metrics.

    Pass thresholds=(30.0, 60.0) to match the labels the app shows. The default
    comes from _determine_thresholds (40/70).

    Returns:
        Accuracy, macro precision/recall/F1, per-class numbers, the confusion
        matrix and the bucketed labels.
    """
    y_true_arr = np.asarray(y_true_scores, dtype=float)
    y_pred_arr = np.asarray(y_pred_scores, dtype=float)

    if thresholds is None:
        thresholds = _determine_thresholds(y_true_arr)

    y_true_cat = [score_to_category(s, thresholds) for s in y_true_arr]
    y_pred_cat = [score_to_category(s, thresholds) for s in y_pred_arr]

    acc = float(accuracy_score(y_true_cat, y_pred_cat))
    prec_macro = float(precision_score(y_true_cat, y_pred_cat, labels=CLASS_NAMES, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_cat, y_pred_cat, labels=CLASS_NAMES, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true_cat, y_pred_cat, labels=CLASS_NAMES, average="macro", zero_division=0))

    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=CLASS_NAMES)
    sk_report = classification_report(
        y_true_cat, y_pred_cat, labels=CLASS_NAMES, output_dict=True, zero_division=0
    )

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "confusion_matrix": cm,
        "class_labels": CLASS_NAMES,
        "per_class": {
            cls: {
                "precision": float(sk_report[cls]["precision"]),
                "recall": float(sk_report[cls]["recall"]),
                "f1_score": float(sk_report[cls]["f1-score"]),
                "support": int(sk_report[cls]["support"]),
            }
            for cls in CLASS_NAMES if cls in sk_report
        },
        "binned_true": y_true_cat,
        "binned_pred": y_pred_cat,
        "thresholds": thresholds,
    }


def evaluate_model(
    model: Any,
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
    model_name: str = "Model",
) -> Dict[str, Any]:
    """Run the model on a test set and collect regression and 3-class metrics.

    Pass X_test as a DataFrame if you want the feature importance plot:
    feature names are only recorded from DataFrame columns. train.py passes
    `.values`, which is why its importance plot always comes out empty.

    Returns:
        Metrics plus y_true / y_pred, the model and the feature names, which is
        what plot_results() expects.
    """
    y_test_arr = np.asarray(y_test, dtype=float)
    y_pred = model.predict(X_test)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_test_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_test_arr, y_pred_arr)))
    r2 = float(r2_score(y_test_arr, y_pred_arr))

    classification_metrics = classification_report_custom(y_test_arr, y_pred_arr)

    return {
        "model_name": model_name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "y_true": y_test_arr,
        "y_pred": y_pred_arr,
        "classification": classification_metrics,
        "model": model,
        "feature_names": list(X_test.columns) if isinstance(X_test, pd.DataFrame) else None,
    }


def _extract_feature_importances(model: Any, feature_names: Optional[List[str]]) -> Optional[pd.Series]:
    """Tree importances, or |coefficients| for linear models. None for SVR (rbf) etc."""
    estimator = model
    if isinstance(model, Pipeline):
        estimator = model.steps[-1][1]

    importances = None
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        coef = estimator.coef_
        importances = np.abs(coef.flatten() if coef.ndim > 1 else coef)

    if importances is not None and feature_names is not None and len(importances) == len(feature_names):
        return pd.Series(importances, index=feature_names).sort_values(ascending=False)
    return None


def plot_results(
    results_dict: Dict[str, Any],
    save_dir: str = "plots",
) -> Dict[str, str]:
    """Save five PNGs for one model's results and return their paths.

    confusion_matrix.png (row-normalised), actual_vs_predicted.png,
    residual_plot.png, feature_importance.png and roc_curves.png.

    Args:
        results_dict: Output of evaluate_model().
        save_dir: Folder to write into (created if needed).

    Returns:
        {plot_name: absolute_path}
    """
    os.makedirs(save_dir, exist_ok=True)
    saved_plots: Dict[str, str] = {}

    y_true = np.asarray(results_dict["y_true"])
    y_pred = np.asarray(results_dict["y_pred"])
    model_name = results_dict.get("model_name", "Model")
    classification = results_dict["classification"]
    cm = classification["confusion_matrix"]
    thresholds = classification.get("thresholds", (40.0, 70.0))

    sns.set_theme(style="whitegrid", font_scale=1.1)

    # 1. Confusion matrix. Each cell shows the count and the share of its true-label row.
    fig, ax = plt.subplots(figsize=(7, 6))
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    annot = np.empty_like(cm).astype(str)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1%})"

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        cbar=True,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", pad=14, fontweight="bold")
    ax.set_xlabel("Predicted Tier", labelpad=10)
    ax.set_ylabel("True Tier", labelpad=10)
    plt.tight_layout()
    cm_path = os.path.abspath(os.path.join(save_dir, "confusion_matrix.png"))
    fig.savefig(cm_path, dpi=300)
    plt.close(fig)
    saved_plots["confusion_matrix"] = cm_path

    # 2. Actual vs predicted. Points on the dashed line are perfect predictions.
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_true, y_pred, alpha=0.6, color="#2b5c8f", edgecolors="w", s=50, label="Predictions")
    min_val = min(float(np.min(y_true)), float(np.min(y_pred)))
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Ideal Fit (y = x)")

    r2_score_val = results_dict.get("r2", 0.0)
    rmse_val = results_dict.get("rmse", 0.0)
    mae_val = results_dict.get("mae", 0.0)
    ax.text(
        0.05, 0.90,
        f"R² = {r2_score_val:.3f}\nRMSE = {rmse_val:.2f}\nMAE = {mae_val:.2f}",
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="#cccccc"),
    )

    ax.set_title(f"Actual vs. Predicted Suitability - {model_name}", pad=14, fontweight="bold")
    ax.set_xlabel("Actual Suitability Score", labelpad=10)
    ax.set_ylabel("Predicted Suitability Score", labelpad=10)
    ax.legend(loc="lower right")
    plt.tight_layout()
    avp_path = os.path.abspath(os.path.join(save_dir, "actual_vs_predicted.png"))
    fig.savefig(avp_path, dpi=300)
    plt.close(fig)
    saved_plots["actual_vs_predicted"] = avp_path

    # 3. Residuals. A funnel or curve here means the error depends on the score.
    fig, ax = plt.subplots(figsize=(8, 6))
    residuals = y_true - y_pred
    ax.scatter(y_pred, residuals, alpha=0.6, color="#d95f02", edgecolors="w", s=50)
    ax.axhline(0, color="black", linestyle="--", lw=1.8)
    ax.set_title(f"Residual Plot - {model_name}", pad=14, fontweight="bold")
    ax.set_xlabel("Fitted Values (Predicted)", labelpad=10)
    ax.set_ylabel("Residuals (Actual - Predicted)", labelpad=10)
    plt.tight_layout()
    res_path = os.path.abspath(os.path.join(save_dir, "residual_plot.png"))
    fig.savefig(res_path, dpi=300)
    plt.close(fig)
    saved_plots["residual_plot"] = res_path

    # 4. Feature importance. Empty placeholder if we have no names or no importances.
    fig, ax = plt.subplots(figsize=(9, 7))
    model_obj = results_dict.get("model")
    feature_names = results_dict.get("feature_names")
    importances = _extract_feature_importances(model_obj, feature_names)

    if importances is not None and not importances.empty:
        top_n = importances.head(15).iloc[::-1]
        ax.barh(top_n.index, top_n.values, color="#386cb0", edgecolor="none")
        ax.set_title(f"Top Feature Importances - {model_name}", pad=14, fontweight="bold")
        ax.set_xlabel("Importance / Coefficient Magnitude", labelpad=10)
    else:
        ax.text(
            0.5, 0.5,
            "Feature importance not directly available\nfor this estimator architecture.",
            ha="center", va="center", fontsize=13, color="#666666"
        )
        ax.set_title(f"Feature Importance - {model_name}", pad=14, fontweight="bold")

    plt.tight_layout()
    fi_path = os.path.abspath(os.path.join(save_dir, "feature_importance.png"))
    fig.savefig(fi_path, dpi=300)
    plt.close(fig)
    saved_plots["feature_importance"] = fi_path

    # 5. One-vs-rest ROC curves.
    # A regressor has no class probabilities, so we invent them from distance to
    # the cut-offs. Treat these AUCs as a rough ranking check, not real calibration.
    fig, ax = plt.subplots(figsize=(8, 7))
    binned_true = classification["binned_true"]

    # NOTE: norm_preds is computed and never used.
    min_p, max_p = float(np.min(y_pred)), float(np.max(y_pred))
    norm_preds = (y_pred - min_p) / (max_p - min_p + 1e-9)

    # The 100.0 below assumes a 0-100 scale even when thresholds were picked for 0-1.
    prob_unsuitable = np.clip((thresholds[0] - y_pred) / (thresholds[0] + 1e-5), 0.0, 1.0)
    prob_suitable = np.clip((y_pred - thresholds[1]) / (100.0 - thresholds[1] + 1e-5), 0.0, 1.0)
    prob_partial = np.clip(1.0 - (prob_unsuitable + prob_suitable), 0.0, 1.0)

    # Make each row sum to 1.
    prob_matrix = np.column_stack([prob_unsuitable, prob_partial, prob_suitable])
    prob_matrix = prob_matrix / (prob_matrix.sum(axis=1, keepdims=True) + 1e-9)

    y_bin = label_binarize(binned_true, classes=CLASS_NAMES)
    if y_bin.shape[1] == 1:
        # label_binarize returns one column only for a 2-class list. With our
        # 3 fixed class names this never happens, so this branch is dead code.
        y_bin = np.hstack([1 - y_bin, y_bin])

    colors = ["#e41a1c", "#ff7f00", "#4daf4a"]
    for i, cls in enumerate(CLASS_NAMES):
        if i < y_bin.shape[1] and np.sum(y_bin[:, i]) > 0:
            fpr, tpr, _ = roc_curve(y_bin[:, i], prob_matrix[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=2, label=f"{cls} (AUC = {roc_auc:.2f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Chance")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_title(f"ROC Curves (One-vs-Rest) - {model_name}", pad=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate", labelpad=10)
    ax.set_ylabel("True Positive Rate", labelpad=10)
    ax.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.abspath(os.path.join(save_dir, "roc_curves.png"))
    fig.savefig(roc_path, dpi=300)
    plt.close(fig)
    saved_plots["roc_curves"] = roc_path

    return saved_plots


def error_analysis(
    model: Any,
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
    test_data_df: Optional[pd.DataFrame] = None,
    n_cases: int = 5,
) -> Dict[str, Any]:
    """Look at the n worst predictions and guess why each one missed.

    The guesses are simple if/else rules on skill match, experience gap and
    education gap. They only run when X_test is a DataFrame, because they look
    features up by name.

    Args:
        model: Fitted pipeline.
        X_test: Test features (a DataFrame, for the rules to fire).
        y_test: True scores.
        test_data_df: The original rows, in the same order as X_test, to attach text snippets.
        n_cases: How many worst cases to report.

    Returns:
        Summary error stats, the worst cases with their guesses, and the indices
        of the best predictions.
    """
    y_true = np.asarray(y_test, dtype=float)
    y_pred = np.asarray(model.predict(X_test), dtype=float)
    errors = y_true - y_pred
    abs_errors = np.abs(errors)

    worst_indices = np.argsort(abs_errors)[::-1][:n_cases]
    best_indices = np.argsort(abs_errors)[:n_cases]

    is_df = isinstance(X_test, pd.DataFrame)
    worst_cases_details: List[Dict[str, Any]] = []

    for idx in worst_indices:
        case: Dict[str, Any] = {
            "index": int(idx),
            "actual_score": float(y_true[idx]),
            "predicted_score": float(y_pred[idx]),
            "error": float(errors[idx]),
            "absolute_error": float(abs_errors[idx]),
            "direction": "Over-predicted" if y_pred[idx] > y_true[idx] else "Under-predicted",
        }

        hypotheses: List[str] = []
        if is_df:
            row = X_test.iloc[idx]
            case["features"] = row.to_dict()

            # Skills: few required skills but scored high, or many skills but scored low.
            skill_match = row.get("skill_match_ratio", 0.0)
            mandatory_match = row.get("mandatory_skill_match", 0.0)
            if mandatory_match < 0.3 and case["direction"] == "Over-predicted":
                hypotheses.append(
                    f"Candidate lacks critical mandatory skills ({mandatory_match:.1%} match), "
                    "yet general features inflated the predicted score."
                )
            elif skill_match > 0.7 and case["direction"] == "Under-predicted":
                hypotheses.append(
                    f"Candidate possesses strong skill overlap ({skill_match:.1%}), "
                    "but experienced severe penalty likely due to experience or education gap."
                )

            # Experience: well short but scored high, or well over but scored low.
            exp_gap = row.get("experience_gap", 0.0)
            if exp_gap < -2.0 and case["direction"] == "Over-predicted":
                hypotheses.append(
                    f"Candidate has significant experience deficit ({exp_gap:.1f} years), "
                    "which the model under-weighted relative to text similarity."
                )
            elif exp_gap > 3.0 and case["direction"] == "Under-predicted":
                hypotheses.append(
                    f"Candidate significantly exceeds experience requirements (+{exp_gap:.1f} years), "
                    "diminishing returns were penalised too aggressively."
                )

            # Education: below the required level but scored high.
            edu_diff = row.get("education_level_diff", 0.0)
            if edu_diff < 0 and case["direction"] == "Over-predicted":
                hypotheses.append(
                    f"Candidate does not meet required educational threshold (level diff: {int(edu_diff)})."
                )

        if not hypotheses:
            hypotheses.append("Divergence driven by non-linear interaction across secondary text features.")

        case["diagnostic_hypothesis"] = " | ".join(hypotheses)

        # First 200 characters of each original column, for eyeballing.
        if test_data_df is not None and idx < len(test_data_df):
            raw_row = test_data_df.iloc[idx]
            case["metadata"] = {
                k: str(v)[:200] for k, v in raw_row.items() if isinstance(v, (str, int, float))
            }

        worst_cases_details.append(case)

    over_predicted_count = int(np.sum(y_pred > y_true))
    under_predicted_count = int(np.sum(y_pred < y_true))

    return {
        "mean_absolute_error": float(np.mean(abs_errors)),
        "max_absolute_error": float(np.max(abs_errors)),
        "median_absolute_error": float(np.median(abs_errors)),
        "over_predicted_count": over_predicted_count,
        "under_predicted_count": under_predicted_count,
        "worst_cases": worst_cases_details,
        "best_indices": [int(i) for i in best_indices],
    }


def cross_validate_model(
    model: Any,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    cv: int = 5,
) -> Dict[str, Any]:
    """Shuffled k-fold CV, reporting mean and std of MAE, RMSE and R².

    Each metric is a separate cross_val_score call, so the model is refit 3 x cv
    times. sklearn's cross_validate with several scorers would do it in one pass.

    NOTE: train.py calls this on the full X, test rows included, with a model
    whose hyperparameters were tuned on the training split. Read the result as a
    stability check, not as an unbiased score.

    Returns:
        *_mean / *_std for each metric, plus the per-fold values.
    """
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)

    mae_scores = -cross_val_score(model, X, y, cv=kfold, scoring="neg_mean_absolute_error")
    mse_scores = -cross_val_score(model, X, y, cv=kfold, scoring="neg_mean_squared_error")
    rmse_scores = np.sqrt(mse_scores)
    r2_scores = cross_val_score(model, X, y, cv=kfold, scoring="r2")

    return {
        "mae_mean": float(np.mean(mae_scores)),
        "mae_std": float(np.std(mae_scores)),
        "rmse_mean": float(np.mean(rmse_scores)),
        "rmse_std": float(np.std(rmse_scores)),
        "r2_mean": float(np.mean(r2_scores)),
        "r2_std": float(np.std(r2_scores)),
        "raw_scores": {
            "mae": [float(s) for s in mae_scores],
            "rmse": [float(s) for s in rmse_scores],
            "r2": [float(s) for s in r2_scores],
        },
    }
