"""Builds the 17 numbers the model sees for one resume/JD pair.

They cover skill overlap, experience, education, TF-IDF similarity, keyword
and domain-word overlap, certifications, and how close the first lines look.
"""

from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import preprocess_job_description, preprocess_resume


# Bump this whenever a feature's meaning changes. A saved model stamped with an
# older version gets retrained by predict._load_model() instead of being reused.
FEATURE_VERSION = "2026-11-29"

FEATURE_NAMES: List[str] = [
    "skill_match_ratio",
    "mandatory_skill_match",
    "optional_skill_match",
    "experience_match_ratio",
    "experience_gap",
    "education_match",
    "education_level_diff",
    "tfidf_cosine_sim",
    "keyword_overlap_ratio",
    "resume_length_tokens",
    "jd_length_tokens",
    "domain_keyword_match",
    "certification_match_score",
    "years_per_skill",
    "role_title_similarity",
    "total_skills_count",
    "skill_gap_count",
]


def _extract_title_snippet(text: str) -> str:
    """Return the first non-empty line, lowercased and cut to 120 characters.

    We assume that line is the job title (for a JD) or the headline (for a resume).
    NOTE: most resumes start with the person's name, so for resumes this usually
    compares a name against a job title.
    """
    if not text or not isinstance(text, str):
        return ""

    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if lines:
        return lines[0][:120].lower()
    return ""


def compute_role_title_similarity(resume_text: str, jd_text: str) -> float:
    """How alike the resume's first line and the JD's first line are, from 0 to 1.

    60% character similarity (difflib) plus 40% word overlap, measured against
    the JD title's words.
    """
    resume_title = _extract_title_snippet(resume_text)
    jd_title = _extract_title_snippet(jd_text)

    if not resume_title or not jd_title:
        return 0.0

    ratio = SequenceMatcher(None, resume_title, jd_title).ratio()

    # Share of the JD title's words that also appear in the resume title.
    res_tokens = set(resume_title.split())
    jd_tokens = set(jd_title.split())
    token_sim = (
        len(res_tokens & jd_tokens) / max(len(jd_tokens), 1)
        if jd_tokens
        else 0.0
    )

    return float(np.clip(0.6 * ratio + 0.4 * token_sim, 0.0, 1.0))


def compute_tfidf_similarity(
    text1: str, text2: str, vectorizer: Optional[TfidfVectorizer] = None
) -> float:
    """Cosine similarity of the two texts' TF-IDF vectors, between 0 and 1.

    Args:
        text1: Usually the cleaned resume.
        text2: Usually the cleaned JD.
        vectorizer: A vectorizer already fitted on a corpus. Without one we fit a
            throwaway vectorizer on just these two texts. Its IDF weights then come
            from 2 documents, so the number isn't comparable with one computed
            from a corpus-fitted vectorizer.

    Returns:
        Similarity in [0, 1], or 0.0 if either text is empty or sklearn errors out.
    """
    if not text1.strip() or not text2.strip():
        return 0.0

    try:
        if vectorizer is not None:
            vectors = vectorizer.transform([text1, text2])
        else:
            local_vec = TfidfVectorizer(max_features=2500, ngram_range=(1, 2))
            vectors = local_vec.fit_transform([text1, text2])

        sim = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
        return float(np.clip(sim, 0.0, 1.0))
    except Exception:
        return 0.0


def extract_features(
    resume_text: Optional[str],
    jd_text: Optional[str],
    tfidf_vectorizer: Optional[TfidfVectorizer] = None,
) -> Dict[str, float]:
    """Compute all 17 features for one resume/JD pair.

    Features:
    1. skill_match_ratio: Jaccard similarity between candidate skills and JD skills
    2. mandatory_skill_match: Fraction of required/mandatory skills satisfied
    3. optional_skill_match: Fraction of preferred/bonus skills satisfied
    4. experience_match_ratio: min(candidate_exp / required_exp, 1.5), or 1.0 if the JD gives no years
    5. experience_gap: candidate_exp - required_exp (can be negative)
    6. education_match: 1.0 if candidate meets or exceeds requirement, 0.0 otherwise
    7. education_level_diff: candidate_level - required_level (ordinal: 0 to 5)
    8. tfidf_cosine_sim: TF-IDF cosine similarity between resume and JD
    9. keyword_overlap_ratio: Overlap of non-stopword tokens relative to JD tokens
    10. resume_length_tokens: Number of non-stopword tokens in resume
    11. jd_length_tokens: Number of non-stopword tokens in JD
    12. domain_keyword_match: Overlap ratio of domain-specific keywords
    13. certification_match_score: Relevant certifications satisfied
    14. years_per_skill: Ratio of experience years to unique skill count
    15. role_title_similarity: Fuzzy match similarity between candidate headline and job title
    16. total_skills_count: Total unique skills present in candidate resume
    17. skill_gap_count: Number of required skills absent from candidate resume

    Args:
        resume_text: The resume as given.
        jd_text: The JD as given.
        tfidf_vectorizer: Corpus-fitted vectorizer. train.py and predict.py both
            leave this as None, which keeps training and serving consistent.

    Returns:
        {feature_name: float}
    """
    # If either side is missing, every feature is 0.
    default_features: Dict[str, float] = {name: 0.0 for name in FEATURE_NAMES}

    if not resume_text or not isinstance(resume_text, str) or not resume_text.strip():
        return default_features

    if not jd_text or not isinstance(jd_text, str) or not jd_text.strip():
        return default_features

    resume_info = preprocess_resume(resume_text)
    jd_info = preprocess_job_description(jd_text)

    resume_skills = set(resume_info.get("skills", []))
    jd_skills = set(jd_info.get("skills", []))
    mandatory_skills = set(jd_info.get("mandatory_skills", []))
    optional_skills = set(jd_info.get("optional_skills", []))

    # 1. Jaccard overlap. Extra resume skills lower it, so a strong candidate with
    #    a long skills list can score lower than one who lists only what the JD asks.
    union_skills = resume_skills | jd_skills
    if union_skills:
        skill_match_ratio = len(resume_skills & jd_skills) / len(union_skills)
    else:
        skill_match_ratio = 0.0

    # 2. Share of required skills the resume covers. If the JD had no clear
    #    "requirements" split we use all of its skills.
    req_skills = mandatory_skills if mandatory_skills else jd_skills
    if req_skills:
        mandatory_skill_match = len(resume_skills & req_skills) / len(req_skills)
        skill_gap_count = float(len(req_skills - resume_skills))
    else:
        mandatory_skill_match = 0.0
        skill_gap_count = 0.0

    # 3. Same idea for nice-to-have skills (0 if the JD lists none).
    if optional_skills:
        optional_skill_match = len(resume_skills & optional_skills) / len(optional_skills)
    else:
        optional_skill_match = 0.0

    # 4 & 5. Experience ratio (capped at 1.5) and raw gap in years.
    cand_exp = float(resume_info.get("experience_years", 0.0))
    req_exp = float(jd_info.get("experience_years", 0.0))

    if req_exp > 0.0:
        experience_match_ratio = min(cand_exp / req_exp, 1.5)
    else:
        # No years asked for, so the requirement is met (same as the dataset generator).
        experience_match_ratio = 1.0

    experience_gap = cand_exp - req_exp

    # 6 & 7. Does the candidate meet the degree bar, and by how many levels.
    cand_edu = int(resume_info.get("education_level", 0))
    req_edu = int(jd_info.get("education_level", 0))

    if req_edu == 0:
        # No degree asked for: any detected education counts as a match.
        education_match = 1.0 if cand_edu >= 1 else 0.0
    else:
        education_match = 1.0 if cand_edu >= req_edu else 0.0

    education_level_diff = float(cand_edu - req_edu)

    # 8. TF-IDF similarity on the cleaned text (word 1-2 grams, not character n-grams).
    tfidf_sim = compute_tfidf_similarity(
        resume_info["cleaned_text"], jd_info["cleaned_text"], tfidf_vectorizer
    )

    # 9. Share of the JD's (non-stopword) words that also appear in the resume.
    resume_tokens = set(resume_info.get("tokens", []))
    jd_tokens = set(jd_info.get("tokens", []))
    if jd_tokens:
        keyword_overlap_ratio = len(resume_tokens & jd_tokens) / len(jd_tokens)
    else:
        keyword_overlap_ratio = 0.0

    # 10 & 11. Document lengths after stopword removal.
    resume_length_tokens = float(resume_info.get("token_count", 0))
    jd_length_tokens = float(jd_info.get("token_count", 0))

    # 12. Share of the JD's domain keywords that the resume also mentions.
    resume_domain = set(resume_info.get("domain_keywords", set()))
    jd_domain = set(jd_info.get("domain_keywords", set()))
    if jd_domain:
        domain_keyword_match = len(resume_domain & jd_domain) / len(jd_domain)
    else:
        domain_keyword_match = 0.0

    # 13. Certifications: overlap if the JD names any, otherwise a small bonus for having some.
    resume_certs = set(resume_info.get("certifications", []))
    jd_certs = set(jd_info.get("certifications", []))
    if jd_certs:
        certification_match_score = len(resume_certs & jd_certs) / len(jd_certs)
    elif resume_certs:
        # The JD asks for none, but certifications still say something. 2+ maxes it out.
        certification_match_score = min(len(resume_certs) / 2.0, 1.0)
    else:
        certification_match_score = 0.0

    # 14. Rough depth-vs-breadth signal: years of experience per listed skill.
    years_per_skill = cand_exp / max(len(resume_skills), 1)

    # 15. First-line similarity (see compute_role_title_similarity).
    role_title_sim = compute_role_title_similarity(resume_text, jd_text)

    # 16. How many known skills the resume lists.
    total_skills_count = float(len(resume_skills))

    features: Dict[str, float] = {
        "skill_match_ratio": float(skill_match_ratio),
        "mandatory_skill_match": float(mandatory_skill_match),
        "optional_skill_match": float(optional_skill_match),
        "experience_match_ratio": float(experience_match_ratio),
        "experience_gap": float(experience_gap),
        "education_match": float(education_match),
        "education_level_diff": float(education_level_diff),
        "tfidf_cosine_sim": float(tfidf_sim),
        "keyword_overlap_ratio": float(keyword_overlap_ratio),
        "resume_length_tokens": float(resume_length_tokens),
        "jd_length_tokens": float(jd_length_tokens),
        "domain_keyword_match": float(domain_keyword_match),
        "certification_match_score": float(certification_match_score),
        "years_per_skill": float(years_per_skill),
        "role_title_similarity": float(role_title_sim),
        "total_skills_count": float(total_skills_count),
        "skill_gap_count": float(skill_gap_count),
    }

    return features


def extract_features_batch(
    data_df: pd.DataFrame,
    resume_col: str = "resume_text",
    jd_col: str = "job_description",
) -> pd.DataFrame:
    """Compute features for every row of a DataFrame.

    Unlike calling extract_features() row by row, this fits one TF-IDF vectorizer
    on all the resumes and JDs first.

    NOTE: nothing in the repo calls this. If you train with it, predict() has to
    use the same fitted vectorizer, or tfidf_cosine_sim will mean something
    different at serving time. Fitting on the full DataFrame before the
    train/test split also leaks test vocabulary into the IDF weights.

    Args:
        data_df: One row per resume/JD pair.
        resume_col: Resume column. A few common names are tried if it's missing.
        jd_col: JD column, with the same fallback.

    Returns:
        DataFrame of FEATURE_NAMES columns, same index as data_df.
    """
    if data_df is None or data_df.empty:
        return pd.DataFrame(columns=FEATURE_NAMES)

    # Column names are matched case-insensitively against a few common aliases.
    cols_lower = {str(c).lower().strip(): c for c in data_df.columns}

    resolved_resume_col = resume_col
    if resolved_resume_col not in data_df.columns:
        for candidate in ["resume", "resume_text", "cv", "candidate_resume", "resume_content"]:
            if candidate in cols_lower:
                resolved_resume_col = cols_lower[candidate]
                break

    resolved_jd_col = jd_col
    if resolved_jd_col not in data_df.columns:
        for candidate in ["job_description", "jd", "job_text", "description", "job_desc"]:
            if candidate in cols_lower:
                resolved_jd_col = cols_lower[candidate]
                break

    # If a column still can't be found we use empty strings, so every feature is 0.
    resumes = data_df[resolved_resume_col].fillna("").astype(str).tolist() if resolved_resume_col in data_df.columns else [""] * len(data_df)
    jds = data_df[resolved_jd_col].fillna("").astype(str).tolist() if resolved_jd_col in data_df.columns else [""] * len(data_df)

    corpus = [r for r in resumes if r.strip()] + [j for j in jds if j.strip()]
    tfidf_vectorizer: Optional[TfidfVectorizer] = None

    if corpus:
        try:
            tfidf_vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
            tfidf_vectorizer.fit(corpus)
        except Exception:
            tfidf_vectorizer = None

    records: List[Dict[str, float]] = []
    for r_text, j_text in zip(resumes, jds):
        feats = extract_features(r_text, j_text, tfidf_vectorizer=tfidf_vectorizer)
        records.append(feats)

    feature_df = pd.DataFrame(records, index=data_df.index)

    # Fixed column order, because the model was trained on this order.
    for col in FEATURE_NAMES:
        if col not in feature_df.columns:
            feature_df[col] = 0.0

    return feature_df[FEATURE_NAMES]
