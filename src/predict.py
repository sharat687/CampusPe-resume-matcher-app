"""
predict.py: the function the app (and anyone else) calls.

predict(resume, jd) takes two plain-text strings and returns a JSON-safe dict:
the 0-100 score, a label, matched/missing skills and a written explanation.

Usage:
    from src.predict import predict
    result = predict(resume_text, job_description_text)
"""

import os
import json
import joblib
import numpy as np
from functools import lru_cache
from pathlib import Path

from src.preprocessing import preprocess_resume, preprocess_job_description, extract_structured_info
from src.feature_extraction import extract_features
from src.utils import (
    clean_text,
    extract_skills_from_text,
    parse_experience_years,
    parse_education_level,
    get_skill_database,
    extract_certifications
)


# What each score band means, shown in the UI and returned in the JSON.
# NOTE: these bands (60/40/20) don't line up with the label cut-offs in
# _get_suitability_label (60/30). A 35 is labelled "Partially Suitable" but
# described here as a "Weak Match".
SCORE_GUIDE = {
    "80-100": "Strong Match — Candidate meets or exceeds most requirements. "
              "High skill overlap, adequate experience, and appropriate qualifications.",
    "60-79":  "Good Match — Candidate meets many core requirements with some gaps. "
              "Worth considering for interview.",
    "40-59":  "Partial Match — Candidate has some relevant skills/experience but "
              "significant gaps exist. May need training or is a stretch candidate.",
    "20-39":  "Weak Match — Major misalignments in skills, experience, or domain. "
              "Unlikely to be a good fit without significant upskilling.",
    "0-19":   "Poor Match — Very little overlap between candidate profile and job "
              "requirements. Different domain or career level entirely."
}

# Display names for the 0-5 levels from utils.parse_education_level().
EDUCATION_LABELS = {
    0: "Unknown/Not Specified",
    1: "High School / Diploma",
    2: "Associate Degree",
    3: "Bachelor's Degree",
    4: "Master's Degree",
    5: "PhD / Doctorate"
}


def _get_model_path():
    """models/best_model.joblib, relative to the repo root."""
    base_dir = Path(__file__).parent.parent
    model_path = base_dir / "models" / "best_model.joblib"
    return model_path


# Column order the model was trained with. This list also exists in train.py,
# evaluate.py, feature_extraction.FEATURE_NAMES and again inside predict().
# Keep them identical (better: import FEATURE_NAMES everywhere).
MODEL_FEATURES = [
    "skill_match_ratio", "mandatory_skill_match", "optional_skill_match",
    "experience_match_ratio", "experience_gap", "education_match",
    "education_level_diff", "tfidf_cosine_sim", "keyword_overlap_ratio",
    "resume_length_tokens", "jd_length_tokens", "domain_keyword_match",
    "certification_match_score", "years_per_skill", "role_title_similarity",
    "total_skills_count", "skill_gap_count"
]


def _train_model_from_dataset(model_path):
    """Train a Random Forest on data/dataset.csv and save it, if possible.

    models/ isn't committed, so on a fresh Streamlit Cloud deploy this runs on the
    first request: feature extraction for all 2,500 rows plus a random search.

    NOTE: this always trains a Random Forest on the full dataset. That isn't the
    model train.py would pick, and it has no held-out test set, so the metrics
    in the README don't describe what the hosted app runs.
    """
    import pandas as pd
    from src.models import train_random_forest

    dataset_path = Path(__file__).parent.parent / "data" / "dataset.csv"
    if not dataset_path.exists():
        return None

    df = pd.read_csv(dataset_path)
    rows = [
        extract_features(str(r.resume_text), str(r.job_description))
        for r in df.itertuples()
    ]
    X = pd.DataFrame(rows).reindex(columns=MODEL_FEATURES, fill_value=0)
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    model = train_random_forest(X.values, df["true_score"].values, tune_hyperparameters=True)

    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
    except OSError:
        pass  # Read-only disk (some hosts): keep using the model in memory.
    return model


@lru_cache(maxsize=1)
def _load_model():
    """Load the saved model, or train one if there's no usable file.

    Cached for the life of the process.
    NOTE: lru_cache also caches a None. If training fails once (e.g. a timeout),
    every later call gets the rule-based fallback until the process restarts.
    """
    model_path = _get_model_path()
    if model_path.exists():
        try:
            return joblib.load(model_path)
        except Exception:
            pass  # Corrupt file, or pickled with another sklearn version. Retrain below.
    try:
        return _train_model_from_dataset(model_path)
    except Exception:
        return None


def _get_suitability_label(score: float) -> str:
    """Map a 0-100 score to a label: >=60 Suitable, >=30 Partially Suitable, else Unsuitable.

    These cut-offs match data/generate_dataset.py. src/evaluation.py uses 40/70,
    so the accuracy it reports is for different buckets than the ones users see.
    """
    if score >= 60:
        return "Suitable"
    elif score >= 30:
        return "Partially Suitable"
    else:
        return "Unsuitable"


def _assess_experience(resume_info: dict, jd_info: dict) -> str:
    """One or two sentences comparing the candidate's years with the JD's.

    NOTE: the years are printed as raw floats, so float maths can show up in the
    text (e.g. a gap of 0.30000000000000004). Round before formatting.
    """
    cand_exp = resume_info.get("experience_years", 0)
    req_exp = jd_info.get("experience_years", 0)
    
    if req_exp == 0 and cand_exp == 0:
        return "Experience requirements not specified in job description. Candidate experience not clearly stated."
    
    if req_exp == 0:
        return (f"No specific experience requirement stated. "
                f"Candidate has approximately {cand_exp} year(s) of experience.")
    
    gap = cand_exp - req_exp
    
    if gap >= 2:
        assessment = (f"Candidate has {cand_exp} year(s) of experience, exceeding the "
                     f"requirement of {req_exp} year(s) by {gap} year(s). "
                     f"Candidate may be overqualified.")
    elif gap >= 0:
        assessment = (f"Candidate has {cand_exp} year(s) of experience, meeting the "
                     f"requirement of {req_exp} year(s).")
    elif gap >= -2:
        assessment = (f"Candidate has {cand_exp} year(s) of experience against a requirement "
                     f"of {req_exp} year(s). Gap of {abs(gap)} year(s) — may be acceptable "
                     f"with strong skills.")
    else:
        assessment = (f"Candidate has {cand_exp} year(s) of experience against a requirement "
                     f"of {req_exp} year(s). Significant gap of {abs(gap)} year(s).")
    
    return assessment


def _assess_qualification(resume_info: dict, jd_info: dict) -> str:
    """Compare degree levels and list any certifications.

    A missing degree on the resume is reported as "couldn't tell", not as a mismatch.
    """
    cand_edu = resume_info.get("education_level", 0)
    req_edu = jd_info.get("education_level", 0)
    
    cand_label = EDUCATION_LABELS.get(cand_edu, "Unknown")
    req_label = EDUCATION_LABELS.get(req_edu, "Unknown")
    
    cand_certs = resume_info.get("certifications", [])
    
    parts = []
    
    if req_edu == 0:
        parts.append(f"No specific education requirement stated. "
                    f"Candidate education: {cand_label}.")
    elif cand_edu >= req_edu:
        parts.append(f"Candidate's {cand_label} meets or exceeds the minimum "
                    f"requirement of {req_label}.")
    elif cand_edu == 0:
        parts.append(f"Candidate's education level could not be determined from the resume. "
                    f"Requirement: {req_label}. "
                    f"NOTE: This is missing information, not a confirmed mismatch.")
    else:
        parts.append(f"Candidate's {cand_label} does not meet the minimum "
                    f"requirement of {req_label}.")
    
    if cand_certs:
        parts.append(f"Relevant certifications found: {', '.join(cand_certs)}.")
    
    return " ".join(parts)


def _generate_explanation(
    score: float,
    features: dict,
    resume_info: dict,
    jd_info: dict,
    matched_skills: list,
    missing_skills: list
) -> str:
    """Build the multi-line explanation shown under the score.

    These thresholds are hand-picked and separate from the model. The text can
    disagree with the score (a strong skills line next to a low number, say).
    """
    explanations = []
    
    label = _get_suitability_label(score)
    explanations.append(f"Overall Suitability: {label} (Score: {score:.1f}/100)")
    explanations.append("")
    
    # Skills (skill_ratio is read but only the mandatory ratio is used below).
    skill_ratio = features.get("skill_match_ratio", 0)
    mandatory_ratio = features.get("mandatory_skill_match", 0)
    
    if mandatory_ratio >= 0.8:
        explanations.append(f"✅ Strong skill alignment ({mandatory_ratio*100:.0f}% of required skills matched).")
    elif mandatory_ratio >= 0.5:
        explanations.append(f"⚠️ Moderate skill alignment ({mandatory_ratio*100:.0f}% of required skills matched).")
    else:
        explanations.append(f"❌ Weak skill alignment ({mandatory_ratio*100:.0f}% of required skills matched).")
    
    # Experience.
    # NOTE: experience_match_ratio is 0 when the JD gives no years, so this prints
    # "Significant experience gap" for every JD without a years requirement.
    exp_match = features.get("experience_match_ratio", 0)
    exp_gap = features.get("experience_gap", 0)
    
    if exp_match >= 1.0:
        explanations.append(f"✅ Experience requirement met or exceeded.")
    elif exp_match >= 0.7:
        explanations.append(f"⚠️ Slightly below experience requirement (gap: {abs(exp_gap):.1f} years).")
    else:
        explanations.append(f"❌ Significant experience gap (gap: {abs(exp_gap):.1f} years).")
    
    # Education.
    edu_match = features.get("education_match", 0)
    if edu_match >= 1:
        explanations.append(f"✅ Education requirement satisfied.")
    elif resume_info.get("education_level", 0) == 0:
        explanations.append(f"⚠️ Education level not found in resume (missing information).")
    else:
        explanations.append(f"❌ Education requirement not met.")
    
    # Plain text similarity (TF-IDF, so word overlap, not meaning).
    tfidf_sim = features.get("tfidf_cosine_sim", 0)
    if tfidf_sim >= 0.3:
        explanations.append(f"✅ High textual relevance between resume and job description (similarity: {tfidf_sim:.2f}).")
    elif tfidf_sim >= 0.15:
        explanations.append(f"⚠️ Moderate textual relevance (similarity: {tfidf_sim:.2f}).")
    else:
        explanations.append(f"❌ Low textual relevance — possible domain mismatch (similarity: {tfidf_sim:.2f}).")
    
    # Skill lists, capped at 10 each so the box stays readable.
    explanations.append("")
    explanations.append("Key Factors:")
    
    if matched_skills:
        explanations.append(f"  • Matched {len(matched_skills)} skill(s): {', '.join(matched_skills[:10])}")
        if len(matched_skills) > 10:
            explanations.append(f"    ... and {len(matched_skills) - 10} more")
    
    if missing_skills:
        explanations.append(f"  • Missing {len(missing_skills)} required skill(s): {', '.join(missing_skills[:10])}")
        if len(missing_skills) > 10:
            explanations.append(f"    ... and {len(missing_skills) - 10} more")
    
    return "\n".join(explanations)


def predict(resume: str, job_description: str) -> dict:
    """Score how well a resume fits a job description.

    Uses the trained model if one can be loaded or trained, and a weighted
    rule-based formula if not. Empty input gives back a 0 score with an error note.

    Args:
        resume (str): Full text of the candidate's resume.
        job_description (str): Full text of the job description/posting.
    
    Returns:
        dict: A JSON-serializable dictionary containing:
            - matching_score (float): Suitability score from 0-100
            - suitability (str): 'Suitable', 'Partially Suitable', or 'Unsuitable'
            - matched_skills (list): Skills found in both resume and JD
            - missing_mandatory_requirements (list): Required skills/qualifications not found
            - experience_assessment (str): Human-readable experience comparison
            - qualification_assessment (str): Human-readable education assessment
            - prediction_explanation (str): Detailed explanation of the prediction
            - score_interpretation (dict): Guide for interpreting score ranges
            - confidence_notes (list): Notes about prediction confidence and data quality
    
    Example:
        >>> result = predict("John Doe, 5 years Python developer...", "Senior Python Developer needed...")
        >>> print(result['matching_score'])
        72.5
        >>> print(result['suitability'])
        'Suitable'
    """
    # NOTE: a non-string argument (None is fine, but e.g. a number) crashes on .strip().
    if not resume or not resume.strip():
        return {
            "matching_score": 0,
            "suitability": "Unsuitable",
            "matched_skills": [],
            "missing_mandatory_requirements": ["Resume text is empty or missing"],
            "experience_assessment": "Cannot assess — no resume provided.",
            "qualification_assessment": "Cannot assess — no resume provided.",
            "prediction_explanation": "No resume text was provided for evaluation.",
            "score_interpretation": SCORE_GUIDE,
            "confidence_notes": ["ERROR: Empty resume provided. Cannot make a prediction."]
        }
    
    if not job_description or not job_description.strip():
        return {
            "matching_score": 0,
            "suitability": "Unsuitable",
            "matched_skills": [],
            "missing_mandatory_requirements": ["Job description is empty or missing"],
            "experience_assessment": "Cannot assess — no job description provided.",
            "qualification_assessment": "Cannot assess — no job description provided.",
            "prediction_explanation": "No job description was provided for evaluation.",
            "score_interpretation": SCORE_GUIDE,
            "confidence_notes": ["ERROR: Empty job description provided. Cannot make a prediction."]
        }
    
    # Step 1: parse both documents.
    # NOTE: skill_db / all_skills are never used, and extract_features() below
    # parses both texts again, so every request does the regex work twice.
    skill_db = get_skill_database()
    all_skills = set()
    for category_skills in skill_db.values():
        all_skills.update(s.lower() for s in category_skills)
    
    resume_info = extract_structured_info(resume, is_resume=True)
    jd_info = extract_structured_info(job_description, is_resume=False)
    
    # Step 2: the 17 model features.
    features = extract_features(resume, job_description)
    
    # Step 3: score it, with the model if we have one.
    confidence_notes = []
    
    model = _load_model()
    
    if model is not None:
        # Same list as MODEL_FEATURES above. Duplicated, so easy to get out of sync.
        feature_names = [
            "skill_match_ratio", "mandatory_skill_match", "optional_skill_match",
            "experience_match_ratio", "experience_gap", "education_match",
            "education_level_diff", "tfidf_cosine_sim", "keyword_overlap_ratio",
            "resume_length_tokens", "jd_length_tokens", "domain_keyword_match",
            "certification_match_score", "years_per_skill", "role_title_similarity",
            "total_skills_count", "skill_gap_count"
        ]
        
        feature_vector = np.array([[features.get(f, 0) for f in feature_names]])
        
        try:
            raw_score = model.predict(feature_vector)[0]
            score = float(np.clip(raw_score, 0, 100))
            confidence_notes.append("Prediction made using trained ML model.")
        except Exception as e:
            # e.g. a model saved with a different feature count. Don't crash the UI.
            score = _rule_based_score(features)
            confidence_notes.append(f"ML model prediction failed ({str(e)}). Using rule-based fallback.")
    else:
        score = _rule_based_score(features)
        confidence_notes.append(
            "No trained ML model found. Using rule-based scoring. "
            "Run 'python train.py' to train the ML model for better predictions."
        )
    
    # Step 4: matched skills use every JD skill, missing ones only the required ones.
    resume_skills = set(s.lower() for s in resume_info.get("skills", []))
    jd_required_skills = set(s.lower() for s in jd_info.get("required_skills", []))
    jd_all_skills = set(s.lower() for s in jd_info.get("skills", []))
    
    matched_skills = sorted(list(resume_skills & jd_all_skills))
    missing_mandatory = sorted(list(jd_required_skills - resume_skills))
    
    # Experience and degree shortfalls go into the same list as sentences, so the
    # UI shows them as "skill" badges too.
    missing_requirements = list(missing_mandatory)
    
    req_exp = jd_info.get("experience_years", 0)
    cand_exp = resume_info.get("experience_years", 0)
    if req_exp > 0 and cand_exp < req_exp:
        missing_requirements.append(
            f"{req_exp}+ years of experience (candidate has ~{cand_exp} years)"
        )
    
    req_edu = jd_info.get("education_level", 0)
    cand_edu = resume_info.get("education_level", 0)
    if req_edu > 0 and cand_edu > 0 and cand_edu < req_edu:
        missing_requirements.append(
            f"{EDUCATION_LABELS.get(req_edu, 'Unknown')} (candidate has {EDUCATION_LABELS.get(cand_edu, 'Unknown')})"
        )
    
    # Step 5: written summaries for experience and education.
    experience_assessment = _assess_experience(resume_info, jd_info)
    qualification_assessment = _assess_qualification(resume_info, jd_info)
    
    # Step 6: the explanation block.
    explanation = _generate_explanation(
        score, features, resume_info, jd_info, matched_skills, missing_mandatory
    )
    
    # Step 7: warn the user when the parser came up empty.
    if resume_info.get("education_level", 0) == 0:
        confidence_notes.append(
            "Education level could not be determined from resume. "
            "This may affect accuracy. Missing information ≠ mismatch."
        )
    
    # NOTE: this only warns when the word "experience" is absent. A resume with an
    # "Experience" section but only dates (2019-2023) gets 0 years and no warning.
    if resume_info.get("experience_years", 0) == 0 and "experience" not in resume.lower():
        confidence_notes.append(
            "Experience years could not be extracted from resume. "
            "Score may be lower than actual suitability."
        )
    
    if len(resume_skills) == 0:
        confidence_notes.append(
            "No skills could be extracted from the resume using the current skill database. "
            "The candidate may have skills not in our taxonomy."
        )
    
    # Step 8: everything below is plain Python types, so json.dumps works on it.
    suitability = _get_suitability_label(score)
    
    result = {
        "matching_score": round(score, 2),
        "suitability": suitability,
        "matched_skills": matched_skills,
        "missing_mandatory_requirements": missing_requirements,
        "experience_assessment": experience_assessment,
        "qualification_assessment": qualification_assessment,
        "prediction_explanation": explanation,
        "score_interpretation": SCORE_GUIDE,
        "confidence_notes": confidence_notes
    }
    
    return result


def _rule_based_score(features: dict) -> float:
    """Hand-weighted score used when there's no model.

    Skills 40%, experience 25%, education 15%, text similarity 20%. Roughly the
    same weights the dataset generator uses, except that the generator's 20%
    is domain match, not text similarity.

    NOTE: a JD with no years gives experience_match_ratio = 0, so that 25% is lost
    and the best possible score drops to 75. The generator gives full experience
    credit in that case.
    """
    skill_score = features.get("mandatory_skill_match", 0) * 0.7 + \
                  features.get("skill_match_ratio", 0) * 0.3
    
    exp_ratio = features.get("experience_match_ratio", 0)
    exp_score = min(exp_ratio, 1.0)  # Extra years beyond the requirement earn nothing more.
    
    edu_score = 1.0 if features.get("education_match", 0) >= 1 else 0.3
    
    semantic_score = (
        features.get("tfidf_cosine_sim", 0) * 0.6 +
        features.get("keyword_overlap_ratio", 0) * 0.4
    )
    # TF-IDF similarity rarely goes above ~0.5 for a resume vs a JD, so double it.
    semantic_score = min(semantic_score * 2, 1.0)

    raw_score = (
        skill_score * 40 +
        exp_score * 25 +
        edu_score * 15 +
        semantic_score * 20
    )
    
    return float(np.clip(raw_score, 0, 100))


# `python -m src.predict` runs one sample pair, as a quick smoke test.
if __name__ == "__main__":
    sample_resume = """
    John Doe
    Senior Software Engineer | 7 years experience
    
    Education: B.Tech in Computer Science from IIT Delhi (2016)
    
    Skills: Python, Java, Machine Learning, SQL, Docker, Kubernetes, 
    AWS, REST APIs, Git, Agile, TensorFlow, Data Analysis
    
    Experience:
    - Senior Software Engineer at TechCorp (2020-2024)
      Led team of 5 engineers, built ML pipelines, deployed services on AWS
    - Software Engineer at StartupXYZ (2017-2020)
      Developed backend services in Python and Java, managed databases
    
    Certifications: AWS Solutions Architect, Google Cloud Professional
    """
    
    sample_jd = """
    Senior Machine Learning Engineer
    
    We are looking for a Senior ML Engineer with 5+ years of experience.
    
    Requirements:
    - Strong proficiency in Python and Machine Learning
    - Experience with TensorFlow or PyTorch
    - Knowledge of SQL and data pipelines
    - Experience with cloud platforms (AWS/GCP/Azure)
    - Docker and Kubernetes experience
    - Bachelor's degree in Computer Science or related field
    
    Nice to have:
    - Experience with MLOps and model deployment
    - Knowledge of distributed systems
    - Research publications
    
    Responsibilities:
    - Design and implement ML models for production
    - Build and maintain data pipelines
    - Collaborate with cross-functional teams
    - Mentor junior engineers
    """
    
    result = predict(sample_resume, sample_jd)
    print(json.dumps(result, indent=2))
