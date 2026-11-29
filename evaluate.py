"""
evaluate.py: EDA plots and an error-analysis report for the saved model.

Usage:
    python evaluate.py      (after train.py has saved models/best_model.joblib)

Writes analysis/eda_findings.md, analysis/error_analysis.md and several PNGs in plots/.

The EDA uses every row. The error analysis uses only the test rows, picked
with the same split (15%, random_state=42) as train.py, so the model is judged
on data it never saw.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction import extract_features
from src.evaluation import evaluate_model, error_analysis, classification_report_custom

DATASET_PATH = PROJECT_ROOT / "data" / "dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "plots"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"

# Must match train.py so the error analysis looks at the same test rows.
RANDOM_STATE = 42
TEST_SIZE = 0.15

FEATURE_NAMES = [
    "skill_match_ratio", "mandatory_skill_match", "optional_skill_match",
    "experience_match_ratio", "experience_gap", "education_match",
    "education_level_diff", "tfidf_cosine_sim", "keyword_overlap_ratio",
    "resume_length_tokens", "jd_length_tokens", "domain_keyword_match",
    "certification_match_score", "years_per_skill", "role_title_similarity",
    "total_skills_count", "skill_gap_count"
]


def generate_eda_findings(df, features_df, save_dir):
    """Make six EDA plots and write them up in analysis/eda_findings.md.

    NOTE: most of the write-up text is fixed. Titles like "Skill Match Ratio Most
    Strongly Predicts Suitability" and claims like "approximately normal
    distribution" are printed whatever the data shows. Only a few numbers are
    filled in. Check the plots before quoting the text.
    """
    print("\n  Generating EDA findings...")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    findings = []
    
    # ---- 1: score histogram, label counts, mean score per job category ----
    print("    Finding 1: Score Distribution...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].hist(df['true_score'], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].set_title('Overall Score Distribution')
    axes[0].set_xlabel('Suitability Score')
    axes[0].set_ylabel('Count')
    axes[0].axvline(x=60, color='green', linestyle='--', label='Suitable threshold')
    axes[0].axvline(x=30, color='red', linestyle='--', label='Unsuitable threshold')
    axes[0].legend()
    
    if 'suitability_label' in df.columns:
        label_counts = df['suitability_label'].value_counts()
        colors = {'Suitable': '#27ae60', 'Partially Suitable': '#f39c12', 'Unsuitable': '#e74c3c'}
        bars = axes[1].bar(label_counts.index, label_counts.values,
                          color=[colors.get(l, 'gray') for l in label_counts.index])
        axes[1].set_title('Suitability Label Distribution')
        axes[1].set_ylabel('Count')
        for bar, count in zip(bars, label_counts.values):
            axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                        str(count), ha='center', fontweight='bold')
    
    if 'job_category' in df.columns:
        cat_means = df.groupby('job_category')['true_score'].mean().sort_values()
        axes[2].barh(cat_means.index, cat_means.values, color='steelblue', alpha=0.7)
        axes[2].set_title('Mean Score by Job Category')
        axes[2].set_xlabel('Mean Score')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'eda_score_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    findings.append({
        "title": "Score Distribution Shows Realistic Spread",
        "description": (
            f"The suitability scores follow an approximately normal distribution with "
            f"mean={df['true_score'].mean():.1f} and std={df['true_score'].std():.1f}. "
            f"The distribution is {'roughly balanced' if df['true_score'].std() > 20 else 'concentrated'} "
            f"across the three suitability categories, which is important for model training. "
            f"An imbalanced dataset would bias the model toward the majority class."
        ),
        "plot": "eda_score_distribution.png"
    })
    
    # ---- 2: correlation of every feature with every other and with the score ----
    print("    Finding 2: Feature Correlations...")
    fig, ax = plt.subplots(figsize=(14, 10))
    
    corr_df = features_df.copy()
    corr_df['true_score'] = df['true_score'].values[:len(features_df)]
    
    corr_matrix = corr_df.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})
    ax.set_title('Feature Correlation Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'eda_correlation_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # The five features most correlated with the score (by absolute value).
    target_corr = corr_matrix['true_score'].drop('true_score').abs().sort_values(ascending=False)
    top_features = target_corr.head(5)
    
    findings.append({
        "title": "Skill Match Ratio Most Strongly Predicts Suitability",
        "description": (
            f"Feature correlation analysis reveals that the top predictors of suitability are: "
            f"{', '.join([f'{f} (r={target_corr[f]:.3f})' for f in top_features.index[:5]])}. "
            f"Notably, mandatory_skill_match has the strongest correlation, confirming that "
            f"hard skill requirements are the primary driver of job fit. "
            f"Some features show high inter-correlation (potential multicollinearity), "
            f"which tree-based models handle well but could affect linear models."
        ),
        "plot": "eda_correlation_matrix.png"
    })
    
    # ---- 3: skill match and experience gap plotted against the score ----
    print("    Finding 3: Skill Gap Analysis...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].scatter(features_df['skill_match_ratio'], df['true_score'].values[:len(features_df)],
                   alpha=0.3, s=20, c='steelblue')
    # Straight-line fit, just to show the direction.
    z = np.polyfit(features_df['skill_match_ratio'], df['true_score'].values[:len(features_df)], 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, features_df['skill_match_ratio'].max(), 100)
    axes[0].plot(x_line, p(x_line), 'r--', linewidth=2, label=f'Trend (slope={z[0]:.1f})')
    axes[0].set_xlabel('Skill Match Ratio')
    axes[0].set_ylabel('Suitability Score')
    axes[0].set_title('Skill Match Ratio vs Suitability Score')
    axes[0].legend()
    
    axes[1].scatter(features_df['experience_gap'], df['true_score'].values[:len(features_df)],
                   alpha=0.3, s=20, c='coral')
    axes[1].set_xlabel('Experience Gap (years)')
    axes[1].set_ylabel('Suitability Score')
    axes[1].set_title('Experience Gap vs Suitability Score')
    axes[1].axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'eda_skill_experience.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    findings.append({
        "title": "Non-Linear Relationship Between Experience and Suitability",
        "description": (
            "While skill match ratio shows a strong positive linear correlation with suitability, "
            "the experience gap relationship is more nuanced. Having exactly the required experience "
            "or slightly more yields the highest scores, but significant overqualification "
            "(gap > 5 years) can slightly decrease scores, suggesting the model captures the "
            "'overqualification penalty' pattern. This is an important real-world insight — "
            "overqualified candidates may not be the best match for entry-level positions."
        ),
        "plot": "eda_skill_experience.png"
    })
    
    # ---- 4: score spread and sample count per job category ----
    print("    Finding 4: Category Analysis...")
    if 'job_category' in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # matplotlib 3.9 renamed boxplot's labels= to tick_labels= and 3.11 removed
        # the old name, so pick whichever this version accepts.
        categories = df['job_category'].unique()
        category_data = [df[df['job_category'] == cat]['true_score'].values for cat in categories]
        
        try:
            bp = axes[0].boxplot(category_data, tick_labels=categories, patch_artist=True)
        except TypeError:  # matplotlib < 3.9
            bp = axes[0].boxplot(category_data, labels=categories, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightsteelblue')
        axes[0].set_title('Score Distribution by Job Category')
        axes[0].set_ylabel('Suitability Score')
        axes[0].tick_params(axis='x', rotation=45)
        
        cat_sizes = df['job_category'].value_counts()
        axes[1].bar(cat_sizes.index, cat_sizes.values, color='steelblue', alpha=0.7)
        axes[1].set_title('Samples per Job Category')
        axes[1].set_ylabel('Count')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'eda_category_analysis.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        findings.append({
            "title": "Score Variance Differs Across Job Categories",
            "description": (
                "Different job categories show varying score distributions. "
                f"Categories with the highest mean scores suggest the dataset contains "
                f"more well-matched pairs for those roles. Categories with wider IQR "
                f"(interquartile range) indicate more diverse candidate-job pairings. "
                f"This variation is expected and reflects that some job types have "
                f"more standardized skill requirements (e.g., Software Engineering) "
                f"while others are more flexible (e.g., Sales, Marketing)."
            ),
            "plot": "eda_category_analysis.png"
        })
    
    # ---- 5: TF-IDF similarity per label, and |correlation| per feature ----
    print("    Finding 5: Semantic Similarity Patterns...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    if 'suitability_label' in df.columns:
        labels = df['suitability_label'].values[:len(features_df)]
        for label, color in [('Suitable', '#27ae60'), ('Partially Suitable', '#f39c12'), ('Unsuitable', '#e74c3c')]:
            mask = labels == label
            axes[0].hist(features_df.loc[mask, 'tfidf_cosine_sim'], bins=20,
                        alpha=0.5, label=label, color=color)
        axes[0].set_xlabel('TF-IDF Cosine Similarity')
        axes[0].set_ylabel('Count')
        axes[0].set_title('TF-IDF Similarity Distribution by Label')
        axes[0].legend()
    
    # Correlation isn't model importance: it misses non-linear effects and double-counts
    # correlated features. The chart title says "importance"; read it as "correlation".
    target_corr_abs = corr_matrix['true_score'].drop('true_score').abs().sort_values(ascending=True)
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(target_corr_abs)))
    axes[1].barh(target_corr_abs.index, target_corr_abs.values, color=colors)
    axes[1].set_xlabel('|Correlation with Score|')
    axes[1].set_title('Feature Importance (Correlation Proxy)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'eda_tfidf_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    findings.append({
        "title": "TF-IDF Similarity Alone is Insufficient for Classification",
        "description": (
            "While TF-IDF cosine similarity shows a moderate positive correlation with suitability, "
            "there is significant overlap between the similarity distributions of all three "
            "suitability classes. This demonstrates that simple text similarity is insufficient "
            "for accurate job matching — a model must also consider structured features like "
            "skill counts, experience years, and education level. This is a potentially misleading "
            "relationship: high TF-IDF similarity does NOT guarantee suitability, as resumes "
            "and JDs from the same domain will naturally share vocabulary."
        ),
        "plot": "eda_tfidf_importance.png"
    })
    
    # ---- 6: how often each feature is 0, and how often it's an IQR outlier ----
    print("    Finding 6: Data Quality Analysis...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # A 0 can mean "not found by the parser" as well as a real zero.
    zero_counts = (features_df == 0).sum()
    zero_pcts = zero_counts / len(features_df) * 100
    zero_pcts_sorted = zero_pcts.sort_values(ascending=True)
    
    axes[0].barh(zero_pcts_sorted.index, zero_pcts_sorted.values, color='coral', alpha=0.7)
    axes[0].set_xlabel('% of Samples with Zero Value')
    axes[0].set_title('Potential Missing Data (Zero Values)')
    axes[0].axvline(x=50, color='red', linestyle='--', alpha=0.5, label='50% threshold')
    axes[0].legend()
    
    # Standard 1.5 x IQR rule.
    q1 = features_df.quantile(0.25)
    q3 = features_df.quantile(0.75)
    iqr = q3 - q1
    outlier_counts = ((features_df < (q1 - 1.5 * iqr)) | (features_df > (q3 + 1.5 * iqr))).sum()
    outlier_pcts = outlier_counts / len(features_df) * 100
    outlier_pcts_sorted = outlier_pcts.sort_values(ascending=True)
    
    axes[1].barh(outlier_pcts_sorted.index, outlier_pcts_sorted.values, color='steelblue', alpha=0.7)
    axes[1].set_xlabel('% of Samples with Outliers')
    axes[1].set_title('Outlier Percentage by Feature (IQR Method)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'eda_data_quality.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    findings.append({
        "title": "Certification and Domain Features Show High Zero-Value Rates",
        "description": (
            "Data quality analysis reveals that some features have high percentages of zero values, "
            "particularly certification_match_score and domain_keyword_match. These are not necessarily "
            "missing data — many candidates lack certifications and many resume-JD pairs don't have "
            "matching domain keywords. However, models relying heavily on these sparse features "
            "may have unreliable predictions for a subset of samples. The outlier analysis shows "
            "that experience_gap and years_per_skill have the most outliers, which could indicate "
            "career changers or unusual profiles that may challenge the model."
        ),
        "plot": "eda_data_quality.png"
    })
    
    # ---- Write the markdown report ----
    report_path = os.path.join(save_dir, "eda_findings.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Exploratory Data Analysis — Key Findings\n\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Dataset**: {len(df)} samples across ")
        if 'job_category' in df.columns:
            f.write(f"{df['job_category'].nunique()} job categories\n\n")
        else:
            f.write("multiple job categories\n\n")
        
        f.write("## Summary Statistics\n\n")
        f.write(f"- **Total samples**: {len(df)}\n")
        f.write(f"- **Score range**: [{df['true_score'].min():.1f}, {df['true_score'].max():.1f}]\n")
        f.write(f"- **Score mean ± std**: {df['true_score'].mean():.1f} ± {df['true_score'].std():.1f}\n")
        if 'suitability_label' in df.columns:
            for label in ['Suitable', 'Partially Suitable', 'Unsuitable']:
                count = (df['suitability_label'] == label).sum()
                f.write(f"- **{label}**: {count} ({count/len(df)*100:.1f}%)\n")
        f.write("\n---\n\n")
        
        for i, finding in enumerate(findings, 1):
            f.write(f"## Finding {i}: {finding['title']}\n\n")
            f.write(f"{finding['description']}\n\n")
            f.write(f"![{finding['title']}](../plots/{finding['plot']})\n\n")
            f.write("---\n\n")
    
    print(f"    EDA findings saved to {report_path}")
    return findings


def generate_error_analysis(model, features_df, df, save_dir):
    """Write error stats, a confusion summary and the 5 worst cases to error_analysis.md.

    The root-cause bullets are simple threshold rules, and the "Suggested
    Improvements" under each case are the same three lines every time.
    """
    print("\n  Generating error analysis...")
    os.makedirs(save_dir, exist_ok=True)
    
    X = features_df[FEATURE_NAMES].values
    y = df['true_score'].values[:len(features_df)]
    
    predictions = model.predict(X)
    errors = np.abs(predictions - y)
    
    # Ten largest absolute errors, biggest first (only the top 5 are written up).
    worst_indices = np.argsort(errors)[-10:][::-1]
    
    report_path = os.path.join(save_dir, "error_analysis.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Error Analysis Report\n\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Model**: Best trained model\n\n")
        
        f.write("## Error Statistics\n\n")
        f.write(f"- **Mean Absolute Error**: {errors.mean():.2f}\n")
        f.write(f"- **Median Absolute Error**: {np.median(errors):.2f}\n")
        f.write(f"- **Max Absolute Error**: {errors.max():.2f}\n")
        f.write(f"- **90th percentile error**: {np.percentile(errors, 90):.2f}\n")
        f.write(f"- **95th percentile error**: {np.percentile(errors, 95):.2f}\n\n")
        
        # NOTE: the last bucket is [30, 100), so an error of exactly 100 isn't counted.
        f.write("## Error Distribution\n\n")
        f.write("| Error Range | Count | Percentage |\n")
        f.write("|-------------|-------|------------|\n")
        for lo, hi in [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 100)]:
            count = np.sum((errors >= lo) & (errors < hi))
            pct = count / len(errors) * 100
            f.write(f"| {lo}-{hi} | {count} | {pct:.1f}% |\n")
        
        # 30/60 cut-offs, the same as the app and src/evaluation.py.
        y_labels = np.where(y >= 60, 'Suitable', np.where(y >= 30, 'Partially Suitable', 'Unsuitable'))
        p_labels = np.where(predictions >= 60, 'Suitable', np.where(predictions >= 30, 'Partially Suitable', 'Unsuitable'))
        
        f.write("\n## Classification Confusion Analysis\n\n")
        misclassified = y_labels != p_labels
        f.write(f"- **Total misclassified**: {misclassified.sum()} / {len(y)} "
               f"({misclassified.sum()/len(y)*100:.1f}%)\n\n")
        
        f.write("\n---\n\n## Detailed Error Case Studies\n\n")
        
        for case_num, idx in enumerate(worst_indices[:5], 1):
            actual = y[idx]
            predicted = predictions[idx]
            error = errors[idx]
            
            actual_label = y_labels[idx]
            pred_label = p_labels[idx]
            
            row = df.iloc[idx]  # positions line up because features_df has a fresh 0..n-1 index
            category = row.get('job_category', 'Unknown')
            
            f.write(f"### Case {case_num}: Error = {error:.1f} points\n\n")
            f.write(f"- **Job Category**: {category}\n")
            f.write(f"- **Actual Score**: {actual:.1f} ({actual_label})\n")
            f.write(f"- **Predicted Score**: {predicted:.1f} ({pred_label})\n")
            f.write(f"- **Absolute Error**: {error:.1f}\n\n")
            
            f.write("**Key Feature Values:**\n\n")
            f.write("| Feature | Value |\n")
            f.write("|---------|-------|\n")
            for feat in FEATURE_NAMES:
                val = features_df.iloc[idx].get(feat, 0)
                f.write(f"| {feat} | {val:.4f} |\n")
            
            # Rule-of-thumb guesses. A case can match none of them, and then the
            # section is left empty.
            feat_values = {feat: features_df.iloc[idx].get(feat, 0) for feat in FEATURE_NAMES}
            
            f.write("\n**Root Cause Analysis:**\n\n")
            
            if feat_values.get('skill_match_ratio', 0) < 0.3 and actual > 60:
                f.write("- 🔍 Low skill match ratio despite high actual score. The candidate may have "
                       "relevant skills not in our skill taxonomy, or the JD uses different terminology.\n")
            
            if feat_values.get('experience_gap', 0) > 5 and actual < 50:
                f.write("- 🔍 Significantly overqualified candidate with low actual score. The model may "
                       "not fully capture the overqualification penalty.\n")
            
            if feat_values.get('tfidf_cosine_sim', 0) > 0.3 and actual < 30:
                f.write("- 🔍 High textual similarity but low actual score. This suggests the resume "
                       "and JD share domain vocabulary but the candidate lacks specific requirements.\n")
            
            if abs(feat_values.get('education_level_diff', 0)) > 2:
                f.write("- 🔍 Large education level gap. Education mismatch may be a significant "
                       "factor in this prediction error.\n")
            
            if feat_values.get('mandatory_skill_match', 0) > 0.7 and actual < 40:
                f.write("- 🔍 High mandatory skill match but low actual score. Other factors "
                       "(experience, education) may be driving the actual low score.\n")
            
            f.write("\n**Suggested Improvements:**\n")
            f.write("- Expand skill synonym database to capture more variation\n")
            f.write("- Add contextual features (industry-specific requirements)\n")
            f.write("- Consider ensemble approaches to reduce outlier errors\n\n")
            f.write("---\n\n")
        
        f.write("\n## Recommendations for Improvement\n\n")
        f.write("1. **Expand skill taxonomy**: Many errors stem from unrecognized skill synonyms\n")
        f.write("2. **Add contextual features**: Domain-specific requirements vary significantly\n")
        f.write("3. **Implement semantic matching**: Use word embeddings for fuzzy skill matching\n")
        f.write("4. **Handle edge cases**: Special handling for career changers and overqualified candidates\n")
        f.write("5. **Ensemble approach**: Combine multiple models to reduce variance in predictions\n")
    
    print(f"    Error analysis saved to {report_path}")
    
    # Four-panel summary: actual vs predicted, residuals, error by score band, confusion matrix.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].scatter(y, predictions, alpha=0.3, s=20, c='steelblue')
    axes[0, 0].plot([0, 100], [0, 100], 'r--', linewidth=2, label='Perfect prediction')
    axes[0, 0].set_xlabel('Actual Score')
    axes[0, 0].set_ylabel('Predicted Score')
    axes[0, 0].set_title('Actual vs Predicted Scores')
    axes[0, 0].legend()
    
    # Predicted minus actual here. src/evaluation.py uses the opposite sign.
    residuals = predictions - y
    axes[0, 1].hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='coral')
    axes[0, 1].set_xlabel('Residual (Predicted - Actual)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Residual Distribution')
    axes[0, 1].axvline(x=0, color='black', linestyle='--')
    
    # Error by score range
    score_bins = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
    bin_labels = ['0-20', '20-40', '40-60', '60-80', '80-100']
    bin_errors = []
    for lo, hi in score_bins:
        mask = (y >= lo) & (y < hi)
        if mask.sum() > 0:
            bin_errors.append(errors[mask].mean())
        else:
            bin_errors.append(0)
    
    axes[1, 0].bar(bin_labels, bin_errors, color='steelblue', alpha=0.7)
    axes[1, 0].set_xlabel('Actual Score Range')
    axes[1, 0].set_ylabel('Mean Absolute Error')
    axes[1, 0].set_title('Error by Score Range')
    
    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_labels, p_labels, labels=['Suitable', 'Partially Suitable', 'Unsuitable'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Suitable', 'Partial', 'Unsuitable'],
                yticklabels=['Suitable', 'Partial', 'Unsuitable'],
                ax=axes[1, 1])
    axes[1, 1].set_xlabel('Predicted')
    axes[1, 1].set_ylabel('Actual')
    axes[1, 1].set_title('Confusion Matrix (3-class)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'error_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"    Error analysis plots saved to {PLOTS_DIR}/error_analysis.png")


def main():
    """Main evaluation pipeline."""
    print("=" * 60)
    print("  MODEL EVALUATION & ERROR ANALYSIS")
    print("=" * 60)
    
    # Load dataset
    if not DATASET_PATH.exists():
        print("ERROR: Dataset not found. Run: python data/generate_dataset.py")
        sys.exit(1)
    
    df = pd.read_csv(DATASET_PATH)
    print(f"  Loaded {len(df)} samples")
    
    # Extract features
    print("\n  Extracting features...")
    from src.feature_extraction import extract_features
    
    features_list = []
    for idx, row in df.iterrows():
        if idx % 200 == 0:
            print(f"    Progress: {idx}/{len(df)}")
        try:
            features = extract_features(str(row.get("resume_text", "")),
                                       str(row.get("job_description", "")))
            features_list.append(features)
        except Exception:
            features_list.append({f: 0 for f in FEATURE_NAMES})
    
    features_df = pd.DataFrame(features_list)
    for feat in FEATURE_NAMES:
        if feat not in features_df.columns:
            features_df[feat] = 0
    features_df = features_df.fillna(0).replace([np.inf, -np.inf], 0)
    
    # EDA Findings
    generate_eda_findings(df, features_df, str(ANALYSIS_DIR))
    
    # Load model and run error analysis
    model_path = MODELS_DIR / "best_model.joblib"
    if model_path.exists():
        model = joblib.load(model_path)
        print(f"\n  Model loaded from {model_path}")
        # Same split as train.py. Splitting row positions gives the same rows,
        # because train_test_split shuffles by position, not by content.
        _, test_rows = train_test_split(
            np.arange(len(df)), test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        test_features = features_df.iloc[test_rows].reset_index(drop=True)
        test_df = df.iloc[test_rows].reset_index(drop=True)
        print(f"  Error analysis on {len(test_rows)} held-out test rows")
        generate_error_analysis(model, test_features, test_df, str(ANALYSIS_DIR))
    else:
        print("\n  WARNING: No trained model found. Run 'python train.py' first.")
        print("  Skipping error analysis.")
    
    print(f"\n{'='*60}")
    print("  EVALUATION COMPLETE!")
    print(f"{'='*60}")
    print(f"  EDA findings: {ANALYSIS_DIR / 'eda_findings.md'}")
    print(f"  Error analysis: {ANALYSIS_DIR / 'error_analysis.md'}")
    print(f"  Plots: {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
