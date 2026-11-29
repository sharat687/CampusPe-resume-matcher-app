"""Utility functions for resume and job description text processing and extraction.

Provides text cleaning, comprehensive skill database management, regex-based experience
and education parsing, certification detection, and domain keyword mapping.
"""

import re
from typing import Dict, List, Optional, Set, Tuple


def clean_text(text: Optional[str]) -> str:
    """Clean and normalize raw text for NLP feature extraction.

    Performs lowercasing, removes URLs, HTML tags, special symbols,
    and collapses redundant whitespaces.

    Args:
        text: Input raw string (resume or job description).

    Returns:
        Cleaned, normalized string. Returns empty string if input is None or non-string.
    """
    if text is None or not isinstance(text, str):
        return ""

    # Convert to lowercase
    cleaned = text.lower()

    # Remove URL links
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)

    # Remove HTML tags
    cleaned = re.sub(r"<.*?>", " ", cleaned)

    # Remove email addresses
    cleaned = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", " ", cleaned)

    # Retain alphanumeric characters, hyphens, pluses (for C++, etc.), slashes, and periods
    # Replace other punctuation and special symbols with spaces
    cleaned = re.sub(r"[^\w\s\+\#\./\-]", " ", cleaned)

    # Replace multiple hyphens or dots with single space if isolated
    cleaned = re.sub(r"\s+[\-\./]\s+", " ", cleaned)

    # Normalize multiple whitespace characters to a single space
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def get_skill_database() -> Dict[str, List[str]]:
    """Return a comprehensive skill taxonomy categorized by technical and domain areas.

    Contains 10 categories with 20+ verified industry skills per category:
    - programming
    - data_science
    - web
    - cloud
    - soft_skills
    - marketing
    - finance
    - healthcare
    - design
    - databases

    Returns:
        Dictionary mapping category names to lists of lowercase skill names.
    """
    skills: Dict[str, List[str]] = {
        "programming": [
            "python", "java", "c++", "c#", "c", "r", "go", "golang", "rust",
            "swift", "kotlin", "php", "typescript", "javascript", "ruby", "scala",
            "perl", "bash", "shell scripting", "powershell", "dart", "matlab",
            "lua", "haskell", "julia", "groovy", "objective-c"
        ],
        "data_science": [
            "machine learning", "deep learning", "natural language processing", "nlp",
            "computer vision", "data analysis", "data mining", "predictive modeling",
            "statistical modeling", "pandas", "numpy", "scipy", "scikit-learn",
            "tensorflow", "pytorch", "keras", "xgboost", "lightgbm", "catboost",
            "statistics", "a/b testing", "big data", "apache spark", "hadoop",
            "tableau", "power bi", "data visualization", "neural networks"
        ],
        "web": [
            "html", "html5", "css", "css3", "react", "react.js", "angular", "angularjs",
            "vue.js", "vue", "node.js", "express.js", "django", "flask", "fastapi",
            "spring boot", "asp.net", "ruby on rails", "laravel", "graphql", "rest api",
            "restful apis", "soap", "webhooks", "microservices", "tailwind css",
            "bootstrap", "jquery", "sass", "next.js", "websockets"
        ],
        "cloud": [
            "aws", "amazon web services", "azure", "google cloud", "gcp", "docker",
            "kubernetes", "terraform", "ansible", "jenkins", "gitlab ci", "ci/cd",
            "linux", "cloud computing", "serverless", "aws lambda", "ec2", "s3",
            "iam", "helm", "prometheus", "grafana", "openstack", "vagrant",
            "devops", "cloudformation", "nginx"
        ],
        "soft_skills": [
            "communication", "leadership", "problem solving", "teamwork",
            "critical thinking", "adaptability", "time management", "collaboration",
            "conflict resolution", "emotional intelligence", "negotiation",
            "presentation skills", "project management", "decision making",
            "creativity", "work ethic", "interpersonal skills", "mentoring",
            "active listening", "strategic thinking", "stress management",
            "organizational skills"
        ],
        "marketing": [
            "digital marketing", "seo", "sem", "content marketing",
            "social media marketing", "email marketing", "google analytics",
            "google ads", "copywriting", "brand management", "market research",
            "campaign management", "crm", "hubspot", "salesforce",
            "conversion rate optimization", "cro", "lead generation",
            "influencer marketing", "affiliate marketing", "marketing strategy",
            "public relations", "social media management"
        ],
        "finance": [
            "financial analysis", "accounting", "financial modeling", "budgeting",
            "forecasting", "risk management", "auditing", "corporate finance",
            "valuation", "excel", "quickbooks", "sap", "accounts payable",
            "accounts receivable", "regulatory compliance", "tax preparation",
            "portfolio management", "investment banking", "financial reporting",
            "payroll", "variance analysis", "bookkeeping"
        ],
        "healthcare": [
            "patient care", "clinical research", "medical records",
            "electronic health records", "ehr", "emr", "hipaa compliance",
            "healthcare management", "phlebotomy", "nursing", "pharmacology",
            "triage", "bls", "cpr", "medical terminology", "patient assessment",
            "infection control", "epidemiology", "health informatics",
            "medical billing", "clinical trials", "medical coding"
        ],
        "design": [
            "ui design", "ux design", "user research", "wireframing", "prototyping",
            "figma", "sketch", "adobe xd", "adobe photoshop", "adobe illustrator",
            "indesign", "graphic design", "responsive design", "interaction design",
            "visual design", "design systems", "usability testing", "typography",
            "3d modeling", "blender", "motion graphics", "user flows"
        ],
        "databases": [
            "sql", "mysql", "postgresql", "mongodb", "redis", "oracle", "cassandra",
            "elasticsearch", "dynamodb", "sqlite", "neo4j", "snowflake", "bigquery",
            "mariadb", "couchdb", "firestore", "ms sql server",
            "database administration", "data warehousing", "etl", "data modeling",
            "query optimization"
        ]
    }
    return skills


def extract_skills_from_text(
    text: str, skill_database: Optional[Dict[str, List[str]]] = None
) -> List[str]:
    """Extract distinct skills from raw or cleaned text using a skill dictionary.

    Matches both multi-word skill phrases and single tokens with word-boundary awareness
    to avoid substring false positives (e.g., 'c' or 'r').

    Args:
        text: Input resume or job description text.
        skill_database: Optional skill dictionary mapping categories to skill lists.
            If None, the default taxonomy from `get_skill_database()` is used.

    Returns:
        Sorted list of unique skills detected in the text.
    """
    if not text or not isinstance(text, str):
        return []

    if skill_database is None:
        skill_database = get_skill_database()

    normalized_text = f" {clean_text(text)} "
    extracted_skills: Set[str] = set()

    # Collect and sort all skills from longest to shortest (multi-word first)
    all_skills = set()
    for cat_skills in skill_database.values():
        for skill in cat_skills:
            all_skills.add(skill.lower().strip())

    sorted_skills = sorted(all_skills, key=lambda s: len(s), reverse=True)

    for skill in sorted_skills:
        # Special handling for single-character or short programming languages: c, r, go
        if skill in {"c", "r"}:
            pattern = rf"(?:\b|(?<=[^a-zA-Z0-9]))[#\+\./]?{re.escape(skill)}(?:\b|(?=[^a-zA-Z0-9]))"
            # Require context like 'c/c++', 'language c', 'experience in r', 'r programming'
            context_pattern = (
                rf"(?:\b(language|programming|developer|in|with)\s+{re.escape(skill)}\b|"
                rf"\b{re.escape(skill)}\s+(programming|language|developer|code)\b|"
                rf"(?:^|\s)(?:c/c\+\+|c\+\+/c|r/python|python/r)(?:\s|$))"
            )
            if re.search(context_pattern, normalized_text):
                extracted_skills.add(skill)
        elif skill == "go":
            context_pattern = (
                r"\b(golang|go\s+language|go\s+programming|go\s+developer|language\s+go)\b"
            )
            if re.search(context_pattern, normalized_text):
                extracted_skills.add(skill)
        else:
            escaped_skill = re.escape(skill)
            # Use negative lookbehind and lookahead to ensure whole word/token match
            pattern = rf"(?<![a-zA-Z0-9]){escaped_skill}(?![a-zA-Z0-9])"
            if re.search(pattern, normalized_text):
                extracted_skills.add(skill)

    return sorted(list(extracted_skills))


def parse_experience_years(text: str) -> float:
    """Extract the candidate's or requirement's years of experience from text.

    Handles varied expressions such as:
    - '5 years', '5+ years', '5 yrs', '5+ yrs'
    - '2-3 years', '2 to 3 years', '3 - 5 yrs'
    - 'minimum 4 years', 'at least 3 years', 'over 6 years'
    - '3.5 years of experience'

    When a range (e.g., '3-5 years') is encountered, the upper bound is selected.
    When multiple experience occurrences are found, the maximum is returned.

    Args:
        text: Input resume or job description text.

    Returns:
        Float representing detected years of experience (0.0 if not detected).
    """
    if not text or not isinstance(text, str):
        return 0.0

    text_lower = text.lower()
    detected_years: List[float] = []

    # Pattern 1: Ranges like '2-3 years', '3 to 5 yrs', '4 - 6+ years'
    range_pattern = re.compile(
        r"(\d+(?:\.\d+)?)\s*(?:-|to|\–|\—)\s*(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)",
        re.IGNORECASE,
    )
    for match in range_pattern.finditer(text_lower):
        try:
            val1 = float(match.group(1))
            val2 = float(match.group(2))
            detected_years.append(max(val1, val2))
        except (ValueError, IndexError):
            continue

    # Pattern 2: Single values like '5+ years', '3 years of experience', 'over 4 yrs'
    single_pattern = re.compile(
        r"(?:at least|minimum|min|over|more than|\+)?\s*(\d+(?:\.\d+)?)\s*(?:\+)?\s*"
        r"(?:years?|yrs?)(?:\s+(?:of\s+)?experience)?",
        re.IGNORECASE,
    )
    for match in single_pattern.finditer(text_lower):
        try:
            val = float(match.group(1))
            # Filter unrealistic values (e.g. 1999 or 2024 if misidentified as years)
            if 0.5 <= val <= 40.0:
                detected_years.append(val)
        except (ValueError, IndexError):
            continue

    # Pattern 3: Prefix experience phrasing like 'experience: 5 years', 'experience of 3 years'
    prefix_pattern = re.compile(
        r"(?:experience|exp)[\s\:\-—]+(?:of\s+)?(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)?",
        re.IGNORECASE,
    )
    for match in prefix_pattern.finditer(text_lower):
        try:
            val = float(match.group(1))
            if 0.5 <= val <= 40.0:
                detected_years.append(val)
        except (ValueError, IndexError):
            continue

    if detected_years:
        return float(max(detected_years))

    return 0.0


def parse_education_level(text: str) -> int:
    """Determine the highest education level referenced in text.

    Ordinal mapping:
    - 5: Doctorate / PhD
    - 4: Master's Degree (M.S., M.Tech, MBA, MCA, M.A., etc.)
    - 3: Bachelor's Degree (B.S., B.Tech, B.E., BBA, B.A., B.Sc., etc.)
    - 2: Associate's Degree (A.S., A.A.)
    - 1: High School / Diploma / Secondary Education
    - 0: Unknown / Unspecified

    Args:
        text: Input resume or job description text.

    Returns:
        Integer score from 0 to 5 representing highest education level detected.
    """
    if not text or not isinstance(text, str):
        return 0

    text_lower = text.lower()

    # PhD / Doctorate (Level 5)
    phd_patterns = [
        r"\bph\.?d\b",
        r"\bdoctorate\b",
        r"\bdoctoral\b",
        r"\bd\.phil\b",
        r"\bpost\-?doc\b"
    ]
    for p in phd_patterns:
        if re.search(p, text_lower):
            return 5

    # Master's Degree (Level 4)
    master_patterns = [
        r"\bmaster(?:'s)?\b",
        r"\bm\.?s\.?\b(?:\s+in|\s+degree|\b)",
        r"\bm\.?sc\.?\b",
        r"\bm\.?tech\b",
        r"\bmtech\b",
        r"\bmba\b",
        r"\bmca\b",
        r"\bm\.?eng\b",
        r"\bm\.?a\.?\b(?:\s+in|\s+degree|\b)",
        r"\bpost[\s\-]graduate\b",
        r"\bpostgraduate\b",
        r"\bmaster of science\b",
        r"\bmaster of technology\b",
        r"\bmaster of business administration\b"
    ]
    for p in master_patterns:
        if re.search(p, text_lower):
            return 4

    # Bachelor's Degree (Level 3)
    bachelor_patterns = [
        r"\bbachelor(?:'s)?\b",
        r"\bb\.?s\.?\b(?:\s+in|\s+degree|\b)",
        r"\bb\.?sc\.?\b",
        r"\bb\.?tech\b",
        r"\bbtech\b",
        r"\bb\.?e\.?\b(?:\s+in|\s+degree|\b)",
        r"\bbe\b(?:\s+in\s+[a-z]+|\s+degree)",
        r"\bbba\b",
        r"\bbca\b",
        r"\bb\.?com\b",
        r"\bb\.?eng\b",
        r"\bb\.?a\.?\b(?:\s+in|\s+degree|\b)",
        r"\bundergraduate\b",
        r"\bdegree in\b",
        r"\buniversity degree\b",
        r"\bcollege degree\b"
    ]
    for p in bachelor_patterns:
        if re.search(p, text_lower):
            return 3

    # Associate's Degree (Level 2)
    associate_patterns = [
        r"\bassociate(?:'s)?\s+degree\b",
        r"\ba\.?s\.?\s+degree\b",
        r"\ba\.?a\.?\s+degree\b",
        r"\bassociate of arts\b",
        r"\bassociate of science\b"
    ]
    for p in associate_patterns:
        if re.search(p, text_lower):
            return 2

    # High School / Secondary / Diploma (Level 1)
    high_school_patterns = [
        r"\bhigh\s+school\b",
        r"\bsecondary\s+school\b",
        r"\bdiploma\b",
        r"\bged\b",
        r"\b12th\s+grade\b",
        r"\b10\+2\b",
        r"\bhigher\s+secondary\b"
    ]
    for p in high_school_patterns:
        if re.search(p, text_lower):
            return 1

    return 0


def extract_certifications(text: str) -> List[str]:
    """Identify common professional industry certifications within text.

    Detects certifications across Cloud (AWS, Azure, GCP), Project Management
    (PMP, Scrum Master, PRINCE2), Security (CISSP, CEH, CompTIA), Finance
    (CPA, CFA), and Quality (Six Sigma).

    Args:
        text: Input resume or job description text.

    Returns:
        List of identified certification names in standard title case format.
    """
    if not text or not isinstance(text, str):
        return []

    text_lower = text.lower()
    found_certs: Set[str] = set()

    cert_definitions: List[Tuple[str, str]] = [
        # Cloud Certifications
        (r"\baws\s+certified\b|\baws\s+solutions?\s+architect\b|\baws\s+developer\b|\baws\s+sysops\b|\baws\s+cloud\s+practitioner\b", "AWS Certified"),
        (r"\bazure\s+certified\b|\bazure\s+solutions?\s+architect\b|\baz[\s\-]?900\b|\baz[\s\-]?104\b|\baz[\s\-]?204\b|\baz[\s\-]?400\b", "Azure Certified"),
        (r"\bgoogle\s+cloud\s+certified\b|\bgcp\s+certified\b|\bprofessional\s+cloud\s+architect\b|\bgcp\s+data\s+engineer\b", "GCP Certified"),
        (r"\bckad\b|\bcka\b|\bcertified\s+kubernetes\b", "Kubernetes Certified (CKA/CKAD)"),
        (r"\bterraform\s+associate\b|\bhashicorp\s+certified\b", "HashiCorp Terraform Certified"),

        # Management and Agile
        (r"\bpmp\b|\bproject\s+management\s+professional\b", "PMP"),
        (r"\bcapm\b|\bcertified\s+associate\s+in\s+project\s+management\b", "CAPM"),
        (r"\bprince2\b", "PRINCE2"),
        (r"\bcsm\b|\bcertified\s+scrum\s*master\b", "Certified Scrum Master (CSM)"),
        (r"\bpsm\b|\bprofessional\s+scrum\s*master\b", "Professional Scrum Master (PSM)"),
        (r"\bpmi[\s\-]acp\b|\bagile\s+certified\s+practitioner\b", "PMI-ACP"),
        (r"\bsix\s+sigma\s+(?:green|black|yellow)\s+belt\b|\blean\s+six\s+sigma\b", "Six Sigma"),
        (r"\bitil\b|\bitil\s+v3\b|\bitil\s+v4\b|\bitil\s+foundation\b", "ITIL"),

        # Cybersecurity and IT
        (r"\bcissp\b|\bcertified\s+information\s+systems\s+security\s+professional\b", "CISSP"),
        (r"\bceh\b|\bcertified\s+ethical\s+hacker\b", "CEH"),
        (r"\bcisa\b|\bcertified\s+information\s+systems\s+auditor\b", "CISA"),
        (r"\bcism\b|\bcertified\s+information\s+security\s+manager\b", "CISM"),
        (r"\bcomptia\s+security\+\b|\bsecurity\+\b", "CompTIA Security+"),
        (r"\bcomptia\s+network\+\b|\bnetwork\+\b", "CompTIA Network+"),
        (r"\bcomptia\s+a\+\b|\ba\+\s+certified\b", "CompTIA A+"),
        (r"\bccna\b|\bcisco\s+certified\s+network\s+associate\b", "CCNA"),
        (r"\bccnp\b|\bcisco\s+certified\s+network\s+professional\b", "CCNP"),

        # Finance and Accounting
        (r"\bcpa\b|\bcertified\s+public\s+accountant\b", "CPA"),
        (r"\bcfa\b|\bchartered\s+financial\s+analyst\b", "CFA"),
        (r"\bcma\b|\bcertified\s+management\s+accountant\b", "CMA"),

        # CRM and Marketing
        (r"\bsalesforce\s+certified\b|\bsalesforce\s+administrator\b|\bsalesforce\s+developer\b", "Salesforce Certified"),
        (r"\bgoogle\s+analytics\s+certified\b|\bgaiq\b", "Google Analytics Certified"),
        (r"\bhubspot\s+certified\b", "HubSpot Certified")
    ]

    for pattern, name in cert_definitions:
        if re.search(pattern, text_lower):
            found_certs.add(name)

    return sorted(list(found_certs))


def compute_domain_keywords() -> Dict[str, Set[str]]:
    """Return verified sets of domain-specific keywords across professional domains.

    Enables computing domain affinity and context overlap between candidates
    and job descriptions.

    Returns:
        Dictionary mapping job category to a set of canonical lowercased domain keywords.
    """
    domain_keywords: Dict[str, Set[str]] = {
        "software_engineering": {
            "algorithm", "data structures", "architecture", "debugging", "unit testing",
            "refactoring", "scalability", "concurrency", "distributed systems", "api",
            "backend", "frontend", "fullstack", "object oriented", "design patterns",
            "version control", "git", "clean code", "sdlc", "agile", "scrum"
        },
        "data_science_ai": {
            "machine learning", "deep learning", "neural network", "regression",
            "classification", "clustering", "feature engineering", "hyperparameter",
            "model evaluation", "cross validation", "nlp", "computer vision",
            "supervised", "unsupervised", "data pipeline", "etl", "statistical analysis",
            "inference", "loss function", "gradient descent", "accuracy", "f1 score"
        },
        "cloud_devops": {
            "infrastructure", "continuous integration", "continuous deployment",
            "containerization", "orchestration", "monitoring", "logging", "alerting",
            "provisioning", "iac", "load balancing", "high availability", "disaster recovery",
            "networking", "virtualization", "cluster", "pipeline", "security group"
        },
        "product_management": {
            "roadmap", "backlog", "user stories", "stakeholder", "kpi", "okr",
            "product lifecycle", "mvp", "market research", "customer journey",
            "prioritization", "go-to-market", "feature spec", "sprint planning",
            "competitive analysis", "user engagement", "retention", "metrics"
        },
        "marketing": {
            "campaign", "funnel", "conversion", "acquisition", "branding", "retention",
            "demographics", "segmentation", "impressions", "click through rate", "ctr",
            "cpc", "roas", "content strategy", "engagement", "reach", "attribution",
            "leads", "organic traffic", "inbound"
        },
        "finance_accounting": {
            "balance sheet", "income statement", "cash flow", "general ledger",
            "reconciliation", "ebitda", "capital expenditure", "working capital",
            "p&l", "gaap", "ifrs", "forecast", "margin", "liquidity", "compliance",
            "internal audit", "taxation", "depreciation", "amortization"
        },
        "healthcare": {
            "clinical", "patient care", "diagnosis", "treatment", "protocol",
            "electronic health records", "hipaa", "pathology", "vitals", "inpatient",
            "outpatient", "healthcare administration", "medical coding", "triage",
            "compliance", "pharmacology", "interventions"
        },
        "ui_ux_design": {
            "user interface", "user experience", "wireframe", "prototype", "mockup",
            "user persona", "usability", "heuristic evaluation", "accessibility", "a11y",
            "design system", "information architecture", "typography", "color palette",
            "user testing", "responsive layout", "microinteraction"
        }
    }
    return domain_keywords
