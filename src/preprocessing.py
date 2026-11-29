"""Text preprocessing pipeline for resumes and job descriptions.

Provides structured information extraction, tokenization with optional NLTK support,
stopword removal, and graceful handling of missing or noisy textual data.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from src.utils import (
    clean_text,
    compute_domain_keywords,
    extract_certifications,
    extract_skills_from_text,
    get_skill_database,
    parse_education_level,
    parse_experience_years,
)

# Standard fallback stopwords when NLTK is unavailable
FALLBACK_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}

# Optional NLTK initialization with silent download / fallback
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    try:
        STOPWORDS = set(stopwords.words("english"))
    except (LookupError, AttributeError):
        try:
            nltk.download("stopwords", quiet=True)
            STOPWORDS = set(stopwords.words("english"))
        except Exception:
            STOPWORDS = FALLBACK_STOPWORDS

    try:
        word_tokenize("initialization test")
        _USE_NLTK_TOKENIZER = True
    except (LookupError, AttributeError):
        try:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            _USE_NLTK_TOKENIZER = True
        except Exception:
            _USE_NLTK_TOKENIZER = False
except Exception:
    STOPWORDS = FALLBACK_STOPWORDS
    _USE_NLTK_TOKENIZER = False


def tokenize_text(cleaned_text: str) -> List[str]:
    """Tokenize cleaned text using NLTK if available, falling back to regex splitting.

    Args:
        cleaned_text: Normalized lowercased string.

    Returns:
        List of alphanumeric and programming token strings.
    """
    if not cleaned_text:
        return []

    if _USE_NLTK_TOKENIZER:
        try:
            tokens = word_tokenize(cleaned_text)
            # Filter punctuation tokens
            return [t for t in tokens if re.search(r"\w", t)]
        except Exception:
            pass

    # Fallback regex tokenization retaining common programming characters like c++, c#, .net
    return re.findall(r"\b[a-zA-Z0-9\+\#\./\-]+\b", cleaned_text)


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove standard English stopwords and single-character noise from tokens.

    Preserves critical single-character programming languages ('c', 'r').

    Args:
        tokens: List of token strings.

    Returns:
        Filtered list of meaningful tokens.
    """
    preserved_single_chars = {"c", "r"}
    return [
        t for t in tokens
        if (t not in STOPWORDS and len(t) > 1) or t in preserved_single_chars
    ]


def _extract_mandatory_and_optional_skills(
    raw_text: str, all_skills: List[str]
) -> Tuple[List[str], List[str]]:
    """Segment skills into mandatory and preferred categories based on section headings.

    Args:
        raw_text: Original job description text.
        all_skills: All unique skills already extracted from the JD.

    Returns:
        Tuple of (mandatory_skills, optional_skills).
    """
    if not all_skills:
        return [], []

    text_lower = raw_text.lower()

    # Identify preferred / nice-to-have section boundaries
    preferred_markers = [
        "preferred qualifications", "preferred skills", "nice to have", "good to have",
        "desired skills", "bonus points", "bonus qualifications", "plus points",
        "optional", "would be a plus", "an advantage"
    ]

    mandatory_markers = [
        "requirements", "required skills", "required qualifications", "minimum qualifications",
        "basic qualifications", "must have", "what you need", "what we are looking for"
    ]

    preferred_pos = -1
    for marker in preferred_markers:
        idx = text_lower.find(marker)
        if idx != -1 and (preferred_pos == -1 or idx < preferred_pos):
            preferred_pos = idx

    mandatory_pos = -1
    for marker in mandatory_markers:
        idx = text_lower.find(marker)
        if idx != -1 and (mandatory_pos == -1 or idx < mandatory_pos):
            mandatory_pos = idx

    if preferred_pos != -1:
        # We found a preferred section
        if mandatory_pos != -1 and mandatory_pos < preferred_pos:
            mandatory_chunk = raw_text[mandatory_pos:preferred_pos]
            preferred_chunk = raw_text[preferred_pos:]
        elif mandatory_pos != -1 and mandatory_pos > preferred_pos:
            preferred_chunk = raw_text[preferred_pos:mandatory_pos]
            mandatory_chunk = raw_text[mandatory_pos:]
        else:
            mandatory_chunk = raw_text[:preferred_pos]
            preferred_chunk = raw_text[preferred_pos:]

        mandatory_skills = extract_skills_from_text(mandatory_chunk)
        optional_skills = extract_skills_from_text(preferred_chunk)

        # Remove overlap: if in mandatory, keep it mandatory
        optional_skills = [s for s in optional_skills if s not in mandatory_skills]

        # If mandatory section didn't catch everything, any remaining skills go to mandatory
        assigned = set(mandatory_skills) | set(optional_skills)
        for s in all_skills:
            if s not in assigned:
                mandatory_skills.append(s)

        return sorted(list(set(mandatory_skills))), sorted(list(set(optional_skills)))

    # If no distinct preferred section is found, all extracted skills are deemed mandatory
    return sorted(all_skills), []


def extract_structured_info(text: Optional[str], is_resume: bool = True) -> Dict[str, Any]:
    """Extract structured attributes, skills, and token representations from raw text.

    Args:
        text: Raw document text (resume or job description).
        is_resume: True if parsing candidate resume, False if parsing job description.

    Returns:
        Dictionary containing cleaned text, tokens, skills, experience, education,
        certifications, and domain keyword matches.
    """
    default_structure: Dict[str, Any] = {
        "raw_text": "",
        "cleaned_text": "",
        "tokens": [],
        "token_count": 0,
        "skills": [],
        "experience_years": 0.0,
        "education_level": 0,
        "certifications": [],
        "domain_keywords": set(),
    }

    if not text or not isinstance(text, str) or not text.strip():
        if not is_resume:
            default_structure["mandatory_skills"] = []
            default_structure["optional_skills"] = []
            default_structure["required_skills"] = []
        return default_structure

    cleaned = clean_text(text)
    raw_tokens = tokenize_text(cleaned)
    filtered_tokens = remove_stopwords(raw_tokens)

    skills = extract_skills_from_text(text)
    experience = parse_experience_years(text)
    education = parse_education_level(text)
    certs = extract_certifications(text)

    # Detect domain keywords present in text
    domain_taxonomies = compute_domain_keywords()
    matched_domains: Set[str] = set()
    cleaned_spaced = f" {cleaned} "
    for domain, kws in domain_taxonomies.items():
        for kw in kws:
            if f" {kw.lower()} " in cleaned_spaced:
                matched_domains.add(kw)

    info: Dict[str, Any] = {
        "raw_text": text,
        "cleaned_text": cleaned,
        "tokens": filtered_tokens,
        "token_count": len(filtered_tokens),
        "skills": skills,
        "experience_years": experience,
        "education_level": education,
        "certifications": certs,
        "domain_keywords": matched_domains,
    }

    if not is_resume:
        mandatory, optional = _extract_mandatory_and_optional_skills(text, skills)
        info["mandatory_skills"] = mandatory
        info["optional_skills"] = optional
        info["required_skills"] = mandatory

    return info


def preprocess_resume(resume_text: Optional[str]) -> Dict[str, Any]:
    """Execute end-to-end preprocessing on a candidate resume.

    Cleans text, tokenizes, removes stopwords, and structures skills,
    experience years, education level, and certifications.

    Args:
        resume_text: Raw resume string.

    Returns:
        Structured dictionary of candidate qualifications with safe defaults.
    """
    return extract_structured_info(resume_text, is_resume=True)


def preprocess_job_description(jd_text: Optional[str]) -> Dict[str, Any]:
    """Execute end-to-end preprocessing on an employer job description.

    Cleans text, tokenizes, extracts mandatory vs optional skill requirements,
    required experience, required education, and domain competencies.

    Args:
        jd_text: Raw job description string.

    Returns:
        Structured dictionary of job requirements with safe defaults.
    """
    return extract_structured_info(jd_text, is_resume=False)
