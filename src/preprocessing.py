"""Turns a raw resume or job description into a dict of structured fields.

Tokenizes (with NLTK when it's installed, a regex otherwise), drops stopwords,
and pulls out skills, years of experience, education level and certifications.
Empty or non-string input gives back a dict of zeros instead of raising.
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

# Used only when NLTK or its stopwords corpus can't be loaded.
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

# Try NLTK first. If the data files are missing we try to download them once,
# and if that fails too we fall back to the regex tokenizer and the list above.
# NOTE: this runs at import time, so a cold start may hit the network.
# NOTE: after downloading punkt we set the flag to True without testing it again.
# If the download quietly failed, tokenize_text() raises and falls back on every call.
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
    """Split cleaned text into tokens, using NLTK if it loaded and a regex if not.

    Args:
        cleaned_text: Lowercased output of clean_text().

    Returns:
        List of tokens. Punctuation-only tokens are dropped.
    """
    if not cleaned_text:
        return []

    if _USE_NLTK_TOKENIZER:
        try:
            tokens = word_tokenize(cleaned_text)
            # word_tokenize returns "," "(" etc. as their own tokens; drop them.
            return [t for t in tokens if re.search(r"\w", t)]
        except Exception:
            pass

    # Regex fallback. A token starts with a letter or digit and may end in + or #,
    # so "c++", "c#" and "node.js" survive whole.
    # NOTE: NLTK's word_tokenize still splits "c++" into "c", "+", "+".
    return re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\+\#\./\-]*[a-zA-Z0-9\+\#]|[a-zA-Z0-9]", cleaned_text)


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Drop English stopwords and one-letter tokens.

    "c" and "r" are kept because they're language names.

    Args:
        tokens: Tokens from tokenize_text().

    Returns:
        The tokens that are left.
    """
    preserved_single_chars = {"c", "r"}
    return [
        t for t in tokens
        if (t not in STOPWORDS and len(t) > 1) or t in preserved_single_chars
    ]


def _extract_mandatory_and_optional_skills(
    raw_text: str, all_skills: List[str]
) -> Tuple[List[str], List[str]]:
    """Split JD skills into must-have and nice-to-have.

    Two signals:
      1. Section headings. We find the first "requirements"-style heading and the
         first "preferred"-style heading and cut the text between them.
      2. Phrases inside a line ("Kafka would be a plus", "Go is optional"). These
         only make the skills on that same line optional.
    A skill that also appears as required somewhere else stays mandatory, and
    anything we can't place counts as mandatory.

    Args:
        raw_text: The job description as given.
        all_skills: Every skill already found in the JD.

    Returns:
        (mandatory_skills, optional_skills)
    """
    if not all_skills:
        return [], []

    text_lower = raw_text.lower()

    # Phrases that start a nice-to-have section.
    preferred_markers = [
        "preferred qualifications", "preferred skills", "nice to have", "good to have",
        "desired skills", "bonus points", "bonus qualifications", "plus points",
    ]

    # Phrases that only mark their own line as optional.
    inline_markers = ["optional", "would be a plus", "is a plus", "an advantage", "a bonus"]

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
        # There is a nice-to-have section. Work out which block comes first.
        if mandatory_pos != -1 and mandatory_pos < preferred_pos:
            mandatory_chunk = raw_text[mandatory_pos:preferred_pos]
            preferred_chunk = raw_text[preferred_pos:]
        elif mandatory_pos != -1 and mandatory_pos > preferred_pos:
            preferred_chunk = raw_text[preferred_pos:mandatory_pos]
            mandatory_chunk = raw_text[mandatory_pos:]
        else:
            mandatory_chunk = raw_text[:preferred_pos]
            preferred_chunk = raw_text[preferred_pos:]
    else:
        mandatory_chunk = raw_text
        preferred_chunk = ""

    # Skills on lines like "Kafka would be a plus" move to the optional side,
    # unless they're also asked for on a normal line.
    marked_lines, plain_lines = [], []
    for line in mandatory_chunk.splitlines():
        if any(marker in line.lower() for marker in inline_markers):
            marked_lines.append(line)
        else:
            plain_lines.append(line)
    plain_mandatory = set(extract_skills_from_text("\n".join(plain_lines)))
    inline_optional = set(extract_skills_from_text("\n".join(marked_lines))) if marked_lines else set()

    optional = set(extract_skills_from_text(preferred_chunk)) if preferred_chunk else set()
    optional |= inline_optional - plain_mandatory
    mandatory = plain_mandatory

    # Keep to the skills found in the whole JD, and a skill listed in both places stays mandatory.
    known = set(all_skills)
    mandatory &= known
    optional = (optional & known) - mandatory

    # Skills mentioned outside both sections (the intro, say) are treated as mandatory.
    for skill in all_skills:
        if skill not in mandatory and skill not in optional:
            mandatory.add(skill)

    return sorted(mandatory), sorted(optional)


def extract_structured_info(text: Optional[str], is_resume: bool = True) -> Dict[str, Any]:
    """Parse a resume or JD into the fields the feature code needs.

    Args:
        text: The raw document.
        is_resume: True for a resume. False for a JD, which also gets
            mandatory_skills / optional_skills / required_skills keys.

    Returns:
        Dict with cleaned text, tokens, skills, experience years, education level,
        certifications and matched domain keywords. Missing text gives zeros/empties.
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

    # Look for domain keywords as whole phrases (padding with spaces avoids partial hits).
    # We keep the keyword itself, not the domain name, so overlap is keyword-level.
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
    """Parse a resume. Thin wrapper around extract_structured_info()."""
    return extract_structured_info(resume_text, is_resume=True)


def preprocess_job_description(jd_text: Optional[str]) -> Dict[str, Any]:
    """Parse a job description, including the mandatory/optional skill split."""
    return extract_structured_info(jd_text, is_resume=False)
