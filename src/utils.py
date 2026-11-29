"""Low-level text helpers shared by the rest of the package.

Text cleaning, the hard-coded skill list, regex parsers for experience and
education, certification lookup, and the domain keyword sets. Everything here
is plain regex and dictionaries, with no ML.
"""

import re
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple


def clean_text(text: Optional[str]) -> str:
    """Lowercase the text and strip URLs, HTML tags, emails and stray symbols.

    Args:
        text: A resume or JD.

    Returns:
        The cleaned string, or "" for None / non-string input.
    """
    if text is None or not isinstance(text, str):
        return ""

    cleaned = text.lower()

    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)  # URLs
    cleaned = re.sub(r"<.*?>", " ", cleaned)                  # HTML tags
    # Emails. The text is already lowercase, so [A-Z|a-z] could just be [a-z]
    # (the "|" inside the class also matches a literal pipe).
    cleaned = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", " ", cleaned)

    # Keep + # . / - because skill names use them (c++, c#, node.js, ci/cd, a/b testing).
    # Every other symbol becomes a space.
    cleaned = re.sub(r"[^\w\s\+\#\./\-]", " ", cleaned)

    # A lone "-", "." or "/" with spaces on both sides is just a separator; drop it.
    cleaned = re.sub(r"\s+[\-\./]\s+", " ", cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def get_skill_database() -> Dict[str, List[str]]:
    """Return the hand-written skill list, grouped by category.

    The first ten (programming, data_science, web, cloud, soft_skills, marketing,
    finance, healthcare, design, databases) have 20-30 names each. The last five
    add the product, sales, HR and other skills that the dataset uses.
    Names are lowercase and written the way clean_text() leaves them (no "&").

    Aliases like "js", "reactjs" or "k8s" are handled by SKILL_SYNONYMS below.

    Returns:
        {category: [skill, ...]}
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
        ],
        "engineering_practices": [
            "git", "system design", "infrastructure as code", "site reliability engineering",
            "cloud networking", "feature engineering"
        ],
        "product": [
            "product strategy", "roadmap planning", "agile/scrum", "user stories",
            "product analytics", "stakeholder management", "jira", "go-to-market",
            "customer interviews", "ux research", "user testing", "information architecture",
            "mobile app design"
        ],
        "sales": [
            "b2b sales", "cold calling", "pipeline management", "client relationship management",
            "contract negotiation", "solution selling", "deal closing", "sales prospecting",
            "content strategy", "marketing automation", "meta ads", "campaign optimization"
        ],
        "hr": [
            "talent acquisition", "technical recruiting", "employee relations",
            "employee onboarding", "performance management", "hris", "workday",
            "compensation and benefits", "labor law compliance", "hr analytics",
            "candidate sourcing"
        ],
        "finance_health_extra": [
            "cash flow analysis", "gaap", "healthcare informatics", "patient data management",
            "good clinical practice", "epic systems", "biostatistics"
        ],
    }
    return skills


# Alias -> name used in get_skill_database(). Keys are matched as whole words in
# cleaned (lowercase) text. When an alias is found, the canonical name is added,
# and if the alias is itself in the skill list it's dropped, so "EHR" and
# "Electronic Health Records" end up as the same single skill. Short ambiguous
# aliases ("cv", "tf", "ts", "epic") are left out because they mean other things.
SKILL_SYNONYMS: Dict[str, str] = {
    # programming / web
    "js": "javascript",
    "es6": "javascript",
    "reactjs": "react",
    "react.js": "react",
    "vue.js": "vue",
    "angularjs": "angular",
    "nodejs": "node.js",
    "node ecosystem": "node.js",
    "golang": "go",
    "rstudio": "r",
    "html5": "html",
    "css3": "css",
    "responsive web design": "responsive design",
    "spring framework": "spring boot",
    "java spring": "spring boot",
    "rest apis": "rest api",
    "restful apis": "rest api",
    "restful web services": "rest api",
    "microservice architecture": "microservices",
    "distributed systems": "microservices",
    # data
    "ml": "machine learning",
    "statistical learning": "machine learning",
    "dl": "deep learning",
    "deep neural nets": "deep learning",
    "neural networks": "deep learning",
    "natural language processing": "nlp",
    "text mining": "nlp",
    "image processing": "computer vision",
    "hypothesis testing": "statistics",
    "distributed analytics": "big data",
    "matplotlib": "data visualization",
    "seaborn": "data visualization",
    "torch": "pytorch",
    "tf 2.x": "tensorflow",
    "sklearn": "scikit-learn",
    "spark": "apache spark",
    "pyspark": "apache spark",
    "data preprocessing": "feature engineering",
    "feature selection": "feature engineering",
    "rdbms": "sql",
    "relational data querying": "sql",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongo": "mongodb",
    # cloud / devops
    "k8s": "kubernetes",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "ubuntu": "linux",
    "rhel": "linux",
    "containerization": "docker",
    "continuous integration": "ci/cd",
    "continuous delivery": "ci/cd",
    "github actions": "ci/cd",
    "version control": "git",
    "github/gitlab": "git",
    "gitops": "git",
    "high-level architecture": "system design",
    "distributed architecture": "system design",
    "iac": "infrastructure as code",
    "cloud automation": "infrastructure as code",
    "sre": "site reliability engineering",
    "slo/sla management": "site reliability engineering",
    "incident response": "site reliability engineering",
    "tcp/ip": "cloud networking",
    "vpc architecture": "cloud networking",
    # product / design
    "scrum": "agile/scrum",
    "sprint planning": "agile/scrum",
    "strategic roadmapping": "product strategy",
    "product vision": "product strategy",
    "feature prioritization": "roadmap planning",
    "milestone tracking": "roadmap planning",
    "user story mapping": "user stories",
    "prds": "user stories",
    "requirements definition": "user stories",
    "funnel analysis": "product analytics",
    "cohort retention": "product analytics",
    "executive communication": "stakeholder management",
    "cross-functional alignment": "stakeholder management",
    "atlassian": "jira",
    "gtm": "go-to-market",
    "product launch execution": "go-to-market",
    "user feedback synthesis": "customer interviews",
    "voice of customer": "customer interviews",
    "competitive intelligence": "market research",
    "user discovery": "market research",
    "hypothesis-driven testing": "a/b testing",
    "user research": "ux research",
    "user experience research": "ux research",
    "qualitative user interviews": "ux research",
    "usability testing": "user testing",
    "moderated usability studies": "user testing",
    "ia navigation flows": "information architecture",
    "mobile-first design": "mobile app design",
    "user interface design": "ui design",
    "user experience design": "ux design",
    "component libraries": "design systems",
    "atomic design": "design systems",
    "micro-interactions": "interaction design",
    "motion design": "interaction design",
    "clickable prototypes": "prototyping",
    "wireframes": "wireframing",
    "mockup creation": "wireframing",
    # marketing / sales
    "google adwords": "google ads",
    "ga4": "google analytics",
    "web traffic analytics": "google analytics",
    "search engine optimization": "seo",
    "search engine marketing": "sem",
    "ppc": "sem",
    "smm": "social media marketing",
    "social media strategy": "social media marketing",
    "email automation": "email marketing",
    "persuasive ad copy": "copywriting",
    "brand storytelling": "copywriting",
    "lead nurturing": "crm",
    "customer lifecycle tracking": "crm",
    "content marketing": "content strategy",
    "editorial management": "content strategy",
    "lifecycle marketing": "marketing automation",
    "drip campaigns": "marketing automation",
    "facebook instagram ads": "meta ads",
    "facebook ads": "meta ads",
    "instagram ads": "meta ads",
    "paid social advertising": "meta ads",
    "roi tracking": "campaign optimization",
    "corporate sales": "b2b sales",
    "cold outreach": "cold calling",
    "direct calling campaigns": "cold calling",
    "sales pipeline tracking": "pipeline management",
    "deal velocity": "pipeline management",
    "key account management": "client relationship management",
    "customer success": "client relationship management",
    "deal terms negotiation": "contract negotiation",
    "commercial closing": "contract negotiation",
    "consultative selling": "solution selling",
    "value-based selling": "solution selling",
    "quota attainment": "deal closing",
    "revenue closing": "deal closing",
    "account mapping": "sales prospecting",
    "territory planning": "sales prospecting",
    "outbound lead gen": "lead generation",
    "prospect qualification": "lead generation",
    "sfdc": "salesforce",
    # finance
    "working capital optimization": "cash flow analysis",
    "treasury management": "cash flow analysis",
    "three-statement modeling": "financial modeling",
    "dcf": "financial modeling",
    "comparable company analysis": "valuation",
    "vlookup": "excel",
    "pivot tables": "excel",
    "financial statement preparation": "financial reporting",
    "statutory reporting": "financial reporting",
    "fp a": "forecasting",
    "general ledger": "accounting",
    "capital allocation": "corporate finance",
    "credit risk analysis": "risk management",
    "financial risk mitigation": "risk management",
    "expense management": "budgeting",
    "variance reporting": "variance analysis",
    # hr
    "full-cycle recruitment": "talent acquisition",
    "staffing strategies": "talent acquisition",
    "engineering recruiting": "technical recruiting",
    "tech talent sourcing": "technical recruiting",
    "workplace culture": "employee relations",
    "new hire orientation": "employee onboarding",
    "induction programs": "employee onboarding",
    "appraisal cycles": "performance management",
    "okr kpi setting": "performance management",
    "human resources information systems": "hris",
    "hr database management": "hris",
    "compensation benefits": "compensation and benefits",
    "total rewards": "compensation and benefits",
    "salary benchmarking": "compensation and benefits",
    "employment regulations": "labor law compliance",
    "eeo/flsa": "labor law compliance",
    "people analytics": "hr analytics",
    "turnover metrics": "hr analytics",
    "linkedin recruiter": "candidate sourcing",
    "passive candidate outreach": "candidate sourcing",
    # healthcare
    "ehr": "electronic health records",
    "emr": "electronic health records",
    "health informatics": "healthcare informatics",
    "health information tech": "healthcare informatics",
    "confidential patient records": "patient data management",
    "clinical data entry": "patient data management",
    "gcp guidelines": "good clinical practice",
    "ich-gcp": "good clinical practice",
    "epic ehr": "epic systems",
    "epic software": "epic systems",
    "clinical statistical analysis": "biostatistics",
    "epidemiological data analysis": "biostatistics",
    "clinical study protocols": "clinical research",
    "hipaa": "hipaa compliance",
    "clinical terminology": "medical terminology",
    "clinical trial coordination": "clinical trials",
    "phase i-iv trials": "clinical trials",
}


@lru_cache(maxsize=4096)
def _whole_word(phrase: str) -> "re.Pattern[str]":
    """Compiled whole-word pattern for a skill or alias, built once and reused.

    There are more skills and aliases than Python's own regex cache holds (512),
    so without this every pattern gets recompiled on every call.
    Lookarounds instead of \\b, because \\b breaks on names that end in a
    symbol, like "c++" or "c#".
    """
    return re.compile(rf"(?<![a-zA-Z0-9]){re.escape(phrase)}(?![a-zA-Z0-9])")


def extract_skills_from_text(
    text: str, skill_database: Optional[Dict[str, List[str]]] = None
) -> List[str]:
    """Find which skills from the skill list appear in the text.

    Skills must appear as whole words ("java" won't match inside "javascript").
    "c", "r" and "go" are too ambiguous for that, so they only count when a word
    like "programming" or "language" sits next to them.

    Args:
        text: A resume or JD (raw or cleaned; we clean it again here).
        skill_database: Custom {category: [skills]} map. Defaults to get_skill_database().

    Returns:
        Sorted list of the skills found.
    """
    if not text or not isinstance(text, str):
        return []

    if skill_database is None:
        skill_database = get_skill_database()

    normalized_text = f" {clean_text(text)} "
    extracted_skills: Set[str] = set()

    # Flatten the categories. Sorting longest-first doesn't change the result
    # (each skill is checked on its own), but it keeps the loop order predictable.
    all_skills = set()
    for cat_skills in skill_database.values():
        for skill in cat_skills:
            all_skills.add(skill.lower().strip())

    sorted_skills = sorted(all_skills, key=lambda s: len(s), reverse=True)

    # clean_text() turns commas into spaces, so list detection for c / r / go
    # has to look at the lowercased original text instead.
    raw_lower = text.lower()

    for skill in sorted_skills:
        # "c", "r" and "go" are normal words too, so a bare match isn't enough.
        if skill in {"c", "r", "go"}:
            if _is_list_item(skill, raw_lower):
                # Written as an item in a list: "Skills: C, C++, R" or "Python, Go, Docker."
                extracted_skills.add(skill)
                continue
            if skill == "go":
                context_pattern = (
                    r"\b(golang|go\s+language|go\s+programming|go\s+developer|language\s+go)\b"
                )
            else:
                # "c/c++", "language c", "in r", "r programming" and similar.
                # NOTE: "in"/"with" still let "lives in c block" through.
                context_pattern = (
                    rf"(?:\b(language|programming|developer|in|with)\s+{re.escape(skill)}\b|"
                    rf"\b{re.escape(skill)}\s+(programming|language|developer|code)\b|"
                    rf"(?:^|\s)(?:c/c\+\+|c\+\+/c|r/python|python/r)(?:\s|$))"
                )
            if re.search(context_pattern, normalized_text):
                extracted_skills.add(skill)
        elif _whole_word(skill).search(normalized_text):
            extracted_skills.add(skill)

    # Map aliases ("k8s", "reactjs", "ehr") to one name each. Only for canonical
    # names in the list being used, so a custom skill list still works.
    for alias, canonical in SKILL_SYNONYMS.items():
        if canonical not in all_skills:
            continue
        if alias in extracted_skills or _whole_word(alias).search(normalized_text):
            extracted_skills.add(canonical)
            # Drop the alias if it's a skill of its own, so one skill isn't counted twice.
            extracted_skills.discard(alias)

    return sorted(list(extracted_skills))


def _is_list_item(skill: str, raw_lower: str) -> bool:
    """True if `skill` sits between list separators, e.g. ", go,", "skills: c," or "- go,"."""
    # A bullet ("- ", "* ") at the start of a line counts as a separator too.
    pattern = rf"(?:^[ \t]*(?:[-*][ \t]+)?|[,;|•·(:])[ \t]*{re.escape(skill)}[ \t]*(?=[,;|•·)\n.]|$)"
    return re.search(pattern, raw_lower, re.MULTILINE) is not None


def parse_experience_years(text: str) -> float:
    """Guess years of experience from phrases like "5+ years" or "3-5 yrs".

    Understands "5 years", "5+ yrs", "2-3 years", "2 to 3 years", "at least 4 years",
    "3.5 years of experience", "experience: 5 years". For a range we take the
    upper bound, and if there are several mentions we return the largest.
    "2 years ago", "25 years old" and "aged 25 years" are ignored.

    NOTE: job dates ("2019 - 2023") aren't read, so a resume with only dates
    returns 0. Summing dates was tried, but it ties the result to today's date and
    disagrees with the dataset, which counts internships as 0 years.

    Args:
        text: A resume or JD.

    Returns:
        Years as a float, 0.0 if nothing matched.
    """
    if not text or not isinstance(text, str):
        return 0.0

    text_lower = text.lower()
    detected_years: List[float] = []

    def plausible(value: float) -> bool:
        # Calendar years ("2015 - 2024 years") and junk fall outside this.
        return 0.5 <= value <= 40.0

    # Ranges: "2-3 years", "3 to 5 yrs", "4 - 6+ years".
    range_pattern = re.compile(
        r"(\d+(?:\.\d+)?)\s*(?:-|to|\–|\—)\s*(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)",
        re.IGNORECASE,
    )
    for match in range_pattern.finditer(text_lower):
        try:
            upper = max(float(match.group(1)), float(match.group(2)))
        except (ValueError, IndexError):
            continue
        if plausible(upper):
            detected_years.append(upper)

    # Single numbers: "5+ years", "3 years of experience", "over 4 yrs".
    # The leading words are optional, so they only document what we expect to see.
    single_pattern = re.compile(
        r"(?:at least|minimum|min|over|more than|\+)?\s*(\d+(?:\.\d+)?)\s*(?:\+)?\s*"
        r"(?:years?|yrs?)\b(?!\s+(?:ago|old)\b)(?:\s+(?:of\s+)?experience)?",
        re.IGNORECASE,
    )
    for match in single_pattern.finditer(text_lower):
        before = text_lower[max(0, match.start(1) - 10):match.start(1)]
        if re.search(r"\b(?:aged|age of|age)\s*$", before):
            continue
        try:
            val = float(match.group(1))
        except (ValueError, IndexError):
            continue
        if plausible(val):
            detected_years.append(val)

    # "experience: 5 years", "experience of 3 years". The unit is optional here,
    # so "Experience: 5" also counts.
    prefix_pattern = re.compile(
        r"(?:experience|exp)[\s\:\-—]+(?:of\s+)?(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)?",
        re.IGNORECASE,
    )
    for match in prefix_pattern.finditer(text_lower):
        try:
            val = float(match.group(1))
        except (ValueError, IndexError):
            continue
        if plausible(val):
            detected_years.append(val)

    if detected_years:
        return float(max(detected_years))

    return 0.0


def parse_education_level(text: str) -> int:
    """Return the highest degree level mentioned anywhere in the text.

    We check from PhD down and stop at the first level that matches. Vague
    phrases like "degree in" or "university degree" are checked last, so
    "Minimum High School degree in ..." stays High School.

    Short forms that are also normal words need dots or a following "in"/"degree":
    "B.E." or "BE degree" count, the word "be" doesn't. Same for MS, MA, BS, BA,
    so "MS Excel" isn't a Master's, and "Scrum Master" isn't either.
    NOTE: the text is scanned as a whole, so "managed a team of PhD researchers"
    still counts as a PhD.

    Levels:
    - 5: Doctorate / PhD
    - 4: Master's Degree (M.S., M.Tech, MBA, MCA, M.A., etc.)
    - 3: Bachelor's Degree (B.S., B.Tech, B.E., BBA, B.A., B.Sc., etc.)
    - 2: Associate's Degree (A.S., A.A.)
    - 1: High School / Diploma / Secondary Education
    - 0: Unknown / Unspecified

    Args:
        text: A resume or JD.

    Returns:
        0-5 (see the levels above).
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
        r"\bmaster['’]?s\b(?!\s+(?:certified|certification))",
        r"\bmaster\s+(?:of|in|degree)\b",
        r"\bm\.s\.?(?![a-z])",
        r"\bms\s+(?:in|degree)\b",
        r"\bm\.?sc\.?\b",
        r"\bm\.?tech\b",
        r"\bmtech\b",
        r"\bmba\b",
        r"\bmca\b",
        r"\bm\.?eng\b",
        r"\bm\.a\.?(?![a-z])",
        r"\bma\s+(?:in|degree)\b",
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
        r"\bbachelor(?:['’]?s)?\b",
        r"\bb\.s\.?(?![a-z])",
        r"\bbs\s+(?:in|degree)\b",
        r"\bb\.?sc\.?\b",
        r"\bb\.?tech\b",
        r"\bbtech\b",
        r"\bb\.e\.?(?![a-z])",
        r"\bbe\s+degree\b",
        r"\bbba\b",
        r"\bbca\b",
        r"\bb\.?com\b",
        r"\bb\.?eng\b",
        r"\bb\.a\.?(?![a-z])",
        r"\bba\s+(?:in|degree)\b",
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

    # Last resort: a degree is mentioned but no level is named. Assume Bachelor's.
    generic_degree_patterns = [
        r"\bundergraduate\b",
        r"\bdegree in\b",
        r"\buniversity degree\b",
        r"\bcollege degree\b",
    ]
    for p in generic_degree_patterns:
        if re.search(p, text_lower):
            return 3

    return 0


def extract_certifications(text: str) -> List[str]:
    """Look for well-known certifications (AWS, Azure, PMP, CISSP, CPA, Six Sigma...).

    Names ending in "+" (Security+, Network+, A+) use (?!\\w) instead of \\b,
    because there's no word boundary between "+" and a following space.
    NOTE: short acronyms like CSM, CMA and PSM can also match tool names.

    Args:
        text: A resume or JD.

    Returns:
        Sorted list of display names, e.g. ["AWS Certified", "PMP"].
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
        (r"\bcomptia\s+security\+(?!\w)|\bsecurity\+(?!\w)", "CompTIA Security+"),
        (r"\bcomptia\s+network\+(?!\w)|\bnetwork\+(?!\w)", "CompTIA Network+"),
        (r"\bcomptia\s+a\+(?!\w)|\ba\+\s+certified\b", "CompTIA A+"),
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
    """Return hand-picked keywords for each job domain.

    Used for the domain_keyword_match feature: what share of the JD's domain
    words also show up in the resume. Some words ("compliance", "retention")
    sit in more than one domain, which is fine because only the words are compared.

    Returns:
        {domain: {keyword, ...}}, all lowercase.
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
        "sales": {
            "quota", "pipeline", "prospecting", "territory", "account executive",
            "cold call", "upsell", "cross-sell", "churn", "deal", "closing", "b2b",
            "saas", "revenue", "negotiation", "lead qualification", "sales cycle"
        },
        "human_resources": {
            "recruitment", "recruiting", "talent", "onboarding", "payroll", "benefits",
            "compensation", "employee engagement", "retention", "performance review",
            "workforce", "hiring", "headcount", "succession planning", "employee relations"
        },
        "ui_ux_design": {
            "user interface", "user experience", "wireframe", "prototype", "mockup",
            "user persona", "usability", "heuristic evaluation", "accessibility", "a11y",
            "design system", "information architecture", "typography", "color palette",
            "user testing", "responsive layout", "microinteraction"
        }
    }
    return domain_keywords
