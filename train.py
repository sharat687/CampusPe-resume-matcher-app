"""
train.py: train the models, pick the best, save it for predict().

Usage:
    python train.py

Steps: load data/dataset.csv, build features, split 70/15/15, train four
regressors (Ridge, Random Forest, XGBoost or GradientBoosting, SVR), pick the
best by validation R², check it on the test split, and save
models/best_model.joblib, models/model_info.json, analysis/model_comparison.md
and the plots in plots/.

NOTE: the best model is saved as trained on the 70% train split. It is not
refit on train + validation before saving.
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# Hides every warning, including convergence and deprecation ones you'd want to see.
warnings.filterwarnings('ignore')

# So `from src...` works when run as `python train.py` from anywhere.
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction import extract_features
from src.models import compare_models, get_best_model
from src.evaluation import (
    evaluate_model, 
    plot_results, 
    cross_validate_model,
    classification_report_custom
)

DATASET_PATH = PROJECT_ROOT / "data" / "dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "plots"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"

# Copy of src.feature_extraction.FEATURE_NAMES. Importing it would stop the two drifting apart.
FEATURE_NAMES = [
    "skill_match_ratio", "mandatory_skill_match", "optional_skill_match",
    "experience_match_ratio", "experience_gap", "education_match",
    "education_level_diff", "tfidf_cosine_sim", "keyword_overlap_ratio",
    "resume_length_tokens", "jd_length_tokens", "domain_keyword_match",
    "certification_match_score", "years_per_skill", "role_title_similarity",
    "total_skills_count", "skill_gap_count"
]

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15


def extract_features_from_dataset(df):
    """Run extract_features() on every row, printing progress every 100 rows.

    Rows that throw get all-zero features instead of stopping the run. Each row
    gets its own 2-document TF-IDF fit, which matches what predict() does.
    """
    print(f"\n{'='*60}")
    print("FEATURE EXTRACTION")
    print(f"{'='*60}")
    print(f"Processing {len(df)} samples...")
    
    features_list = []
    start_time = time.time()
    
    for idx, row in df.iterrows():
        if idx % 100 == 0 and idx > 0:
            elapsed = time.time() - start_time
            rate = idx / elapsed
            remaining = (len(df) - idx) / rate
            print(f"  Progress: {idx}/{len(df)} ({idx/len(df)*100:.1f}%) "
                  f"- ETA: {remaining:.0f}s")
        
        try:
            features = extract_features(
                str(row.get("resume_text", "")),
                str(row.get("job_description", ""))
            )
            features_list.append(features)
        except Exception as e:
            print(f"  Warning: Error extracting features for row {idx}: {e}")
            features_list.append({f: 0 for f in FEATURE_NAMES})
    
    elapsed = time.time() - start_time
    print(f"  Feature extraction complete in {elapsed:.1f}s "
          f"({len(df)/elapsed:.1f} samples/sec)")
    
    features_df = pd.DataFrame(features_list)

    # Add any missing columns and fix the order.
    for feat in FEATURE_NAMES:
        if feat not in features_df.columns:
            features_df[feat] = 0
    
    return features_df[FEATURE_NAMES]


def save_model_comparison(results, best_model_name, save_path):
    """Write a markdown table of validation metrics (plus 3-class test accuracy).

    NOTE: the "Accuracy (3-class)" column uses evaluation.py's 40/70 buckets,
    not the 30/60 labels the app shows.
    """
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("# Model Comparison Results\n\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Best Model**: {best_model_name}\n\n")
        
        f.write("## Performance Summary\n\n")
        f.write("| Model | MAE | RMSE | R² | Accuracy (3-class) |\n")
        f.write("|-------|-----|------|-----|--------------------|\n")
        
        def _fmt(value):
            return f"{value:.4f}" if isinstance(value, (int, float)) else "N/A"

        for name, metrics in results.items():
            f.write(f"| {name} | {_fmt(metrics.get('mae'))} | "
                   f"{_fmt(metrics.get('rmse'))} | "
                   f"{_fmt(metrics.get('r2'))} | "
                   f"{_fmt(metrics.get('accuracy'))} |\n")
        
        f.write("\n## Detailed Results\n\n")
        for name, metrics in results.items():
            f.write(f"### {name}\n\n")
            for metric, value in metrics.items():
                if isinstance(value, float):
                    f.write(f"- **{metric}**: {value:.4f}\n")
                elif isinstance(value, dict):
                    f.write(f"- **{metric}**: \n")
                    for k, v in value.items():
                        f.write(f"  - {k}: {v}\n")
                else:
                    f.write(f"- **{metric}**: {value}\n")
            f.write("\n")
    
    print(f"\n  Model comparison saved to {save_path}")


def main():
    """Run the whole training job. Exits with code 1 if the dataset is missing."""
    print("=" * 60)
    print("  CAMPUSPE RESUME-JOB SUITABILITY MATCHER")
    print("  Model Training Pipeline")
    print("=" * 60)
    print(f"  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # ---- Step 1: Load Dataset ----
    print(f"\n{'='*60}")
    print("STEP 1: LOADING DATASET")
    print(f"{'='*60}")
    
    if not DATASET_PATH.exists():
        print(f"ERROR: Dataset not found at {DATASET_PATH}")
        print("Please run: python data/generate_dataset.py")
        sys.exit(1)
    
    df = pd.read_csv(DATASET_PATH)
    print(f"  Loaded {len(df)} samples from {DATASET_PATH}")
    print(f"  Columns: {list(df.columns)}")
    
    # Verify required columns
    required = ["resume_text", "job_description", "true_score"]
    for col in required:
        if col not in df.columns:
            print(f"ERROR: Missing required column: {col}")
            sys.exit(1)
    
    # Print label distribution
    if "suitability_label" in df.columns:
        print(f"\n  Label Distribution:")
        for label, count in df["suitability_label"].value_counts().items():
            print(f"    {label}: {count} ({count/len(df)*100:.1f}%)")
    
    # ---- Step 2: Extract Features ----
    X = extract_features_from_dataset(df)
    y = df["true_score"].values
    
    print(f"\n  Feature matrix shape: {X.shape}")
    print(f"  Target range: [{y.min():.1f}, {y.max():.1f}], mean: {y.mean():.1f}")
    
    # Shouldn't happen given the guards in extract_features, but sklearn would refuse NaN/inf.
    X = X.fillna(0)
    X = X.replace([np.inf, -np.inf], 0)
    
    # ---- Step 3: Split Data ----
    print(f"\n{'='*60}")
    print("STEP 3: DATA SPLITTING")
    print(f"{'='*60}")
    
    from sklearn.model_selection import train_test_split
    
    # Hold out 15% as the test set first.
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Then take 15% of the original size as validation (0.15 / 0.85 of what's left).
    val_ratio = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=RANDOM_STATE
    )
    
    # Split the raw rows the same way (same seed, same length) so they line up
    # with X_test / X_val. NOTE: df_test and df_val are never used afterwards.
    _, _, df_temp, df_test = train_test_split(
        X, df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    _, _, _, df_val = train_test_split(
        X_temp, df_temp, test_size=val_ratio, random_state=RANDOM_STATE
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Validation: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # ---- Step 4: Train and Compare Models ----
    print(f"\n{'='*60}")
    print("STEP 4: MODEL TRAINING & COMPARISON")
    print(f"{'='*60}")
    
    results = compare_models(
        X_train.values, y_train,
        X_val.values, y_val
    )
    
    # ---- Step 5: pick the best model by validation R² ----
    best_model_name, best_model = get_best_model(results)
    
    print(f"\n  🏆 Best Model: {best_model_name}")
    
    # ---- Step 6: Evaluate on Test Set ----
    print(f"\n{'='*60}")
    print("STEP 6: TEST SET EVALUATION")
    print(f"{'='*60}")
    
    test_metrics = evaluate_model(
        best_model, X_test.values, y_test, best_model_name
    )
    
    print(f"\n  Test Set Results ({best_model_name}):")
    for metric, value in test_metrics.items():
        if isinstance(value, float):
            print(f"    {metric}: {value:.4f}")
    
    # ---- Step 7: Cross-Validation ----
    print(f"\n{'='*60}")
    print("STEP 7: CROSS-VALIDATION")
    print(f"{'='*60}")
    
    # NOTE: this runs on ALL rows, test set included, so it isn't independent of
    # the test numbers above. Use X_temp / y_temp to keep the test set untouched.
    cv_results = cross_validate_model(best_model, X.values, y, cv=5)
    print(f"\n  5-Fold CV Results:")
    for metric, value in cv_results.items():
        if isinstance(value, float):
            print(f"    {metric}: {value:.4f}")
    
    # ---- Step 8: Generate Plots ----
    print(f"\n{'='*60}")
    print("STEP 8: GENERATING PLOTS")
    print(f"{'='*60}")
    
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # Test-set metrics for every model. Only the 3-class accuracy is used later
    # (in the comparison report). Only the best model gets plotted.
    all_results = {}
    for name, data in results.items():
        model = data.get("model")
        if model is not None:
            metrics = evaluate_model(model, X_test.values, y_test, name)
            metrics["predictions"] = model.predict(X_test.values)
            all_results[name] = metrics
    
    # NOTE: test_metrics came from X_test.values (no column names), so the
    # feature importance plot always says "not available".
    try:
        plot_results(test_metrics, str(PLOTS_DIR))
        print(f"  Plots saved to {PLOTS_DIR}/")
    except Exception as e:
        print(f"  Warning: plot generation failed ({e}); continuing to save model.")
    
    # ---- Step 9: Save Best Model ----
    print(f"\n{'='*60}")
    print("STEP 9: SAVING MODEL")
    print(f"{'='*60}")
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)
    print(f"  Best model saved to {model_path}")
    
    # Saved next to the model so you can tell later what it expects and how it scored.
    feature_info = {
        "feature_names": FEATURE_NAMES,
        "best_model": best_model_name,
        "test_metrics": {k: v for k, v in test_metrics.items() if isinstance(v, (int, float, str))},
        "cv_metrics": {k: v for k, v in cv_results.items() if isinstance(v, (int, float, str))},
        "training_date": datetime.now().isoformat()
    }
    
    with open(MODELS_DIR / "model_info.json", 'w') as f:
        json.dump(feature_info, f, indent=2, default=str)
    print(f"  Model info saved to {MODELS_DIR / 'model_info.json'}")
    
    # ---- Step 10: Save Model Comparison Report ----
    print(f"\n{'='*60}")
    print("STEP 10: SAVING REPORTS")
    print(f"{'='*60}")
    
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    
    # Validation metrics for every model, plus test accuracy where we have it.
    comparison_data = {}
    for name, data in results.items():
        comparison_data[name] = {
            k: v for k, v in data.get("val_metrics", {}).items()
            if isinstance(v, (int, float))
        }
        if name in all_results:
            acc = all_results[name].get("classification", {}).get("accuracy")
            if isinstance(acc, (int, float)):
                comparison_data[name]["accuracy"] = acc
    
    save_model_comparison(
        comparison_data, 
        best_model_name,
        ANALYSIS_DIR / "model_comparison.md"
    )
    
    # ---- Done ----
    print(f"\n{'='*60}")
    print("  TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"  Best Model: {best_model_name}")
    print(f"  Test MAE: {test_metrics.get('mae', 'N/A')}")
    print(f"  Test R²: {test_metrics.get('r2', 'N/A')}")
    print(f"  Model saved to: {model_path}")
    print(f"  Plots saved to: {PLOTS_DIR}/")
    print(f"\n  To run predictions:")
    print(f"    from src.predict import predict")
    print(f"    result = predict(resume_text, job_description)")
    print(f"\n  To launch the UI:")
    print(f"    streamlit run app.py")
    print(f"\n  Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
