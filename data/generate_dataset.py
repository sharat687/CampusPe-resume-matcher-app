"""
Synthetic Resume-Job Matching Dataset Generator
==============================================
Generates a realistic, diverse dataset of resume and job description pairs
with ground truth suitability scores and multi-dimensional attribute features.

Covers 10 job categories:
- Software Engineering
- Data Science
- DevOps
- Product Management
- Design
- Marketing
- Finance
- HR
- Sales
- Healthcare

Author: CampusPe Resume Matcher Team
"""

import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


# ============================================================================
# 1. CONSTANTS & DOMAIN DATA CATALOGS
# ============================================================================

CATEGORIES: List[str] = [
    "Software Engineering",
    "Data Science",
    "DevOps",
    "Product Management",
    "Design",
    "Marketing",
    "Finance",
    "HR",
    "Sales",
    "Healthcare",
]

EDUCATION_LEVELS: List[str] = [
    "High School",
    "Associate Degree",
    "Bachelor's",
    "Master's",
    "Ph.D.",
]

EDU_RANKS: Dict[str, int] = {
    "High School": 0,
    "Associate Degree": 1,
    "Bachelor's": 2,
    "Master's": 3,
    "Ph.D.": 4,
}

# Domain adjacency matrix for cross-category relevance (0-100 scale)
DOMAIN_ADJACENCY: Dict[Tuple[str, str], float] = {
    ("Software Engineering", "DevOps"): 75.0,
    ("DevOps", "Software Engineering"): 75.0,
    ("Software Engineering", "Data Science"): 70.0,
    ("Data Science", "Software Engineering"): 70.0,
    ("Software Engineering", "Product Management"): 65.0,
    ("Product Management", "Software Engineering"): 65.0,
    ("Data Science", "DevOps"): 55.0,
    ("DevOps", "Data Science"): 55.0,
    ("Data Science", "Product Management"): 50.0,
    ("Product Management", "Data Science"): 50.0,
    ("Product Management", "Design"): 65.0,
    ("Design", "Product Management"): 65.0,
    ("Product Management", "Marketing"): 55.0,
    ("Marketing", "Product Management"): 55.0,
    ("Product Management", "Sales"): 45.0,
    ("Sales", "Product Management"): 45.0,
    ("Design", "Marketing"): 50.0,
    ("Marketing", "Design"): 50.0,
    ("Design", "Software Engineering"): 45.0,
    ("Software Engineering", "Design"): 45.0,
    ("Marketing", "Sales"): 70.0,
    ("Sales", "Marketing"): 70.0,
    ("Finance", "Data Science"): 45.0,
    ("Data Science", "Finance"): 45.0,
    ("Finance", "Sales"): 35.0,
    ("Sales", "Finance"): 35.0,
    ("HR", "Sales"): 35.0,
    ("Sales", "HR"): 35.0,
    ("HR", "Marketing"): 30.0,
    ("Marketing", "HR"): 30.0,
    ("Healthcare", "Data Science"): 45.0,
    ("Data Science", "Healthcare"): 45.0,
}

# Canonical skills per category with rich synonym variations
CATEGORY_SKILLS: Dict[str, Dict[str, List[str]]] = {
    "Software Engineering": {
        "Python": ["Python", "Python 3", "Python/Django"],
        "JavaScript": ["JavaScript", "JS", "ES6+", "Modern JavaScript"],
        "TypeScript": ["TypeScript", "TS"],
        "React": ["React", "React.js", "ReactJS"],
        "Node.js": ["Node.js", "NodeJS", "Node ecosystem"],
        "Java": ["Java", "Core Java", "Java 17/21"],
        "Spring Boot": ["Spring Boot", "Spring Framework", "Java Spring"],
        "C++": ["C++", "Modern C++ (14/17/20)"],
        "Go": ["Go", "Golang"],
        "REST APIs": ["REST APIs", "RESTful Web Services", "API Design"],
        "Microservices": ["Microservices", "Microservice Architecture", "Distributed Systems"],
        "SQL": ["SQL", "Relational Databases (SQL)", "RDBMS"],
        "PostgreSQL": ["PostgreSQL", "Postgres", "PSQL"],
        "MongoDB": ["MongoDB", "Mongo NoSQL"],
        "Redis": ["Redis", "In-memory Caching (Redis)"],
        "Docker": ["Docker", "Containerization (Docker)"],
        "Git": ["Git", "Version Control (Git)", "GitHub/GitLab"],
        "System Design": ["System Design", "High-Level Architecture", "Distributed Architecture"],
        "GraphQL": ["GraphQL", "Apollo GraphQL"],
        "CI/CD": ["CI/CD", "CI/CD Automation", "GitLab CI / GitHub Actions"],
    },
    "Data Science": {
        "Python": ["Python", "Python 3", "Data Stack (Python)"],
        "R": ["R", "R Programming", "R/RStudio"],
        "SQL": ["SQL", "Advanced SQL", "Relational Data Querying"],
        "Machine Learning": ["Machine Learning", "ML", "Statistical Learning", "Predictive Modeling"],
        "Deep Learning": ["Deep Learning", "DL", "Neural Networks", "Deep Neural Nets"],
        "Scikit-learn": ["Scikit-learn", "sklearn", "Scikit-Learn ML"],
        "Pandas": ["Pandas", "Pandas & NumPy", "Data Manipulation (Pandas)"],
        "NumPy": ["NumPy", "Numerical Computing (NumPy)"],
        "TensorFlow": ["TensorFlow", "TF 2.x", "TensorFlow/Keras"],
        "PyTorch": ["PyTorch", "Torch", "PyTorch Framework"],
        "NLP": ["Natural Language Processing", "NLP", "Text Mining", "LLM Prompting & NLP"],
        "Computer Vision": ["Computer Vision", "CV", "Image Processing"],
        "Statistics": ["Applied Statistics", "Statistical Modeling", "Hypothesis Testing"],
        "Spark": ["Apache Spark", "Spark", "PySpark"],
        "Tableau": ["Tableau", "Tableau BI", "Interactive Dashboards (Tableau)"],
        "Feature Engineering": ["Feature Engineering", "Data Preprocessing", "Feature Selection"],
        "Big Data": ["Big Data Technologies", "Big Data", "Distributed Analytics"],
        "Data Visualization": ["Data Visualization", "Matplotlib/Seaborn", "Business Intelligence"],
    },
    "DevOps": {
        "Linux": ["Linux Administration", "Linux/Unix", "Ubuntu/RHEL"],
        "Bash": ["Bash Scripting", "Shell Scripting", "Bash/Shell"],
        "Docker": ["Docker", "Docker Containers", "Containerization"],
        "Kubernetes": ["Kubernetes", "K8s", "K8s Orchestration"],
        "Terraform": ["Terraform", "IaC (Terraform)", "HashiCorp Terraform"],
        "AWS": ["AWS", "Amazon Web Services", "AWS Cloud Services"],
        "Azure": ["Microsoft Azure", "Azure Cloud", "Azure DevOps"],
        "GCP": ["Google Cloud Platform", "GCP"],
        "CI/CD": ["CI/CD Pipelines", "CI/CD", "Continuous Integration / Continuous Delivery"],
        "Jenkins": ["Jenkins", "Jenkins Automation Server"],
        "Ansible": ["Ansible", "Ansible Configuration Management"],
        "Prometheus": ["Prometheus", "Prometheus Monitoring"],
        "Grafana": ["Grafana", "Grafana Dashboards"],
        "Git": ["Git", "GitOps", "Version Control"],
        "Helm": ["Helm", "Helm Charts"],
        "Networking": ["Cloud Networking", "TCP/IP & DNS", "VPC Architecture"],
        "Site Reliability": ["SRE Principles", "SLO/SLA Management", "Incident Response"],
        "Infrastructure as Code": ["Infrastructure as Code", "IaC", "Cloud Automation"],
    },
    "Product Management": {
        "Product Strategy": ["Product Strategy", "Strategic Roadmapping", "Product Vision"],
        "Roadmap Planning": ["Roadmap Planning", "Feature Prioritization", "Milestone Tracking"],
        "Agile/Scrum": ["Agile/Scrum", "Scrum Framework", "Sprint Planning"],
        "User Stories": ["User Story Mapping", "PRDs & User Stories", "Requirements Definition"],
        "Market Research": ["Market Research", "Competitive Intelligence", "User Discovery"],
        "Product Analytics": ["Product Analytics", "Funnel Analysis", "Cohort Retention"],
        "A/B Testing": ["A/B Testing", "Experimentation", "Hypothesis-Driven Testing"],
        "Stakeholder Management": ["Stakeholder Management", "Executive Communication", "Cross-Functional Alignment"],
        "Wireframing": ["Wireframing", "Rapid Prototyping", "Mockup Creation"],
        "Jira": ["Jira", "Jira Software", "Atlassian Workflow"],
        "SQL": ["SQL", "Data Extraction (SQL)", "Product Metrics Analysis"],
        "Go-to-Market (GTM)": ["Go-to-Market (GTM)", "GTM Strategy", "Product Launch Execution"],
        "Customer Interviews": ["Customer Interviews", "User Feedback Synthesis", "Voice of Customer (VoC)"],
    },
    "Design": {
        "Figma": ["Figma", "Figma Components & Auto-layout", "Figma Prototyping"],
        "UI Design": ["UI Design", "User Interface Design", "Visual UI Design"],
        "UX Research": ["UX Research", "User Experience Research", "Qualitative User Interviews"],
        "Design Systems": ["Design Systems", "Component Libraries", "Atomic Design"],
        "Wireframing": ["Wireframing", "Low-Fidelity Wireframes", "Schematic Layouts"],
        "Prototyping": ["Interactive Prototyping", "High-Fidelity Prototyping", "Clickable Prototypes"],
        "Adobe XD": ["Adobe XD", "Adobe Creative Cloud"],
        "Sketch": ["Sketch", "Sketch App"],
        "User Testing": ["User Testing", "Usability Testing", "Moderated Usability Studies"],
        "Information Architecture": ["Information Architecture", "IA & Navigation Flows"],
        "Mobile App Design": ["Mobile App Design (iOS/Android)", "Mobile-First Design"],
        "Interaction Design": ["Interaction Design", "Micro-interactions", "Motion Design"],
        "CSS/HTML": ["HTML5/CSS3", "Responsive Web Design", "Basic Front-end Tech"],
    },
    "Marketing": {
        "SEO": ["SEO", "Search Engine Optimization", "Technical & On-Page SEO"],
        "SEM": ["SEM", "Search Engine Marketing", "Paid Search (PPC)"],
        "Google Ads": ["Google Ads", "Google AdWords", "Search & Display Ads"],
        "Content Strategy": ["Content Strategy", "Content Marketing", "Editorial Management"],
        "Social Media Marketing": ["Social Media Marketing", "SMM", "Social Media Strategy"],
        "Email Marketing": ["Email Marketing", "Email Automation & Newsletters"],
        "Google Analytics": ["Google Analytics", "GA4", "Web Traffic Analytics"],
        "Copywriting": ["Copywriting", "Persuasive Ad Copy", "Brand Storytelling"],
        "Marketing Automation": ["Marketing Automation", "Lifecycle Marketing", "Drip Campaigns"],
        "HubSpot": ["HubSpot", "HubSpot Marketing Hub", "Inbound Marketing"],
        "Meta Ads": ["Meta Ads", "Facebook & Instagram Ads", "Paid Social Advertising"],
        "CRM": ["CRM Management", "Lead Nurturing", "Customer Lifecycle Tracking"],
        "Campaign Optimization": ["Campaign Optimization", "Conversion Rate Optimization (CRO)", "ROI Tracking"],
    },
    "Finance": {
        "Financial Modeling": ["Financial Modeling", "Three-Statement Modeling", "DCF & LBO Models"],
        "Valuation": ["Valuation", "Business Valuation", "Comparable Company Analysis"],
        "Excel": ["Advanced Excel", "Financial Spreadsheets (Excel)", "VLOOKUP & Pivot Tables"],
        "Financial Reporting": ["Financial Reporting", "Financial Statement Preparation", "Statutory Reporting"],
        "Forecasting": ["Financial Forecasting", "Budgeting & Forecasting", "FP&A"],
        "Accounting": ["Accounting", "Corporate Accounting", "General Ledger"],
        "Corporate Finance": ["Corporate Finance", "Strategic Capital Allocation"],
        "Risk Management": ["Risk Management", "Financial Risk Mitigation", "Credit Risk Analysis"],
        "SAP": ["SAP ERP", "SAP Financials (FI/CO)", "ERP Accounting"],
        "Budgeting": ["Annual Budgeting", "Budget Variance Analysis", "Expense Management"],
        "Cash Flow Analysis": ["Cash Flow Analysis", "Working Capital Optimization", "Treasury Management"],
        "GAAP": ["US GAAP", "GAAP Compliance", "Accounting Standards (GAAP/IFRS)"],
        "Variance Analysis": ["Variance Analysis", "P&L Variance Reporting"],
    },
    "HR": {
        "Talent Acquisition": ["Talent Acquisition", "Full-Cycle Recruitment", "Staffing Strategies"],
        "Technical Recruiting": ["Technical Recruiting", "Engineering Recruiting", "Tech Talent Sourcing"],
        "Employee Relations": ["Employee Relations", "Conflict Resolution", "Workplace Culture"],
        "Onboarding": ["Employee Onboarding", "New Hire Orientation", "Induction Programs"],
        "Performance Management": ["Performance Management", "Appraisal Cycles", "OKR & KPI Setting"],
        "HRIS": ["HRIS", "Human Resources Information Systems", "HR Database Management"],
        "Workday": ["Workday", "Workday HCM", "Workday Administration"],
        "Compensation & Benefits": ["Compensation & Benefits", "Total Rewards Planning", "Salary Benchmarking"],
        "Labor Law Compliance": ["Labor Law Compliance", "Employment Regulations", "EEO/FLSA Compliance"],
        "HR Analytics": ["HR Analytics", "People Analytics", "Retention & Turnover Metrics"],
        "Sourcing": ["Candidate Sourcing", "LinkedIn Recruiter", "Passive Candidate Outreach"],
    },
    "Sales": {
        "B2B Sales": ["B2B Sales", "Enterprise B2B Sales", "Corporate Sales"],
        "Lead Generation": ["Lead Generation", "Outbound Lead Gen", "Inbound Prospect Qualification"],
        "Cold Calling": ["Cold Calling", "Cold Outreach", "Direct Calling Campaigns"],
        "Pipeline Management": ["Pipeline Management", "Sales Pipeline Tracking", "Deal Velocity"],
        "Salesforce": ["Salesforce", "Salesforce CRM", "SFDC Management"],
        "Client Relationship Management": ["Client Relationship Management", "Key Account Management", "Customer Success"],
        "Contract Negotiation": ["Contract Negotiation", "Deal Terms Negotiation", "Commercial Closing"],
        "Solution Selling": ["Solution Selling", "Consultative Selling", "Value-Based Selling"],
        "Closing": ["Deal Closing", "Quota Attainment", "Revenue Closing"],
        "Prospecting": ["Sales Prospecting", "Account Mapping", "Territory Planning"],
        "CRM": ["CRM Software", "CRM Pipeline Hygiene", "HubSpot Sales / Salesforce"],
    },
    "Healthcare": {
        "Clinical Research": ["Clinical Research", "Clinical Study Protocols", "GCP Clinical Trials"],
        "Healthcare Informatics": ["Healthcare Informatics", "Health Informatics", "Health Information Tech"],
        "Electronic Health Records (EHR)": ["Electronic Health Records (EHR)", "EHR Systems", "EMR Management"],
        "HIPAA Compliance": ["HIPAA Compliance", "Patient Privacy & HIPAA", "Regulatory Compliance (HIPAA)"],
        "Medical Terminology": ["Medical Terminology", "Clinical Terminology", "Medical Coding Concepts"],
        "Patient Data Management": ["Patient Data Management", "Confidential Patient Records", "Clinical Data Entry"],
        "Clinical Trials": ["Clinical Trials", "Phase I-IV Trials", "Clinical Trial Coordination"],
        "GCP Guidelines": ["GCP Guidelines", "Good Clinical Practice (GCP)", "ICH-GCP Regulations"],
        "EPIC Systems": ["EPIC Systems", "Epic EHR", "Epic Software"],
        "Biostatistics": ["Biostatistics", "Clinical Statistical Analysis", "Epidemiological Data Analysis"],
    },
}

JOB_TITLES: Dict[str, List[str]] = {
    "Software Engineering": [
        "Software Engineer",
        "Senior Software Engineer",
        "Full Stack Developer",
        "Backend Engineer",
        "Frontend Engineer",
        "Lead Software Engineer",
        "Systems Software Developer",
    ],
    "Data Science": [
        "Data Scientist",
        "Senior Data Scientist",
        "Machine Learning Engineer",
        "Data Analyst",
        "AI Research Scientist",
        "Analytics Engineer",
    ],
    "DevOps": [
        "DevOps Engineer",
        "Senior DevOps Engineer",
        "Site Reliability Engineer (SRE)",
        "Cloud Infrastructure Engineer",
        "Platform Engineer",
    ],
    "Product Management": [
        "Product Manager",
        "Senior Product Manager",
        "Technical Product Manager",
        "Associate Product Manager",
        "Director of Product Management",
    ],
    "Design": [
        "UI/UX Designer",
        "Senior Product Designer",
        "UX Researcher",
        "Visual Designer",
        "Interaction Designer",
    ],
    "Marketing": [
        "Digital Marketing Manager",
        "Content Marketing Specialist",
        "Growth Marketer",
        "SEO/SEM Strategist",
        "Performance Marketing Lead",
    ],
    "Finance": [
        "Financial Analyst",
        "Senior Financial Analyst",
        "FP&A Manager",
        "Investment Banking Associate",
        "Corporate Accountant",
    ],
    "HR": [
        "Human Resources Manager",
        "Technical Recruiter",
        "Talent Acquisition Specialist",
        "HR Business Partner (HRBP)",
        "People Operations Coordinator",
    ],
    "Sales": [
        "Account Executive",
        "Enterprise Sales Manager",
        "Business Development Representative (BDR)",
        "Sales Director",
        "Solutions Consultant",
    ],
    "Healthcare": [
        "Clinical Research Coordinator",
        "Healthcare Informatics Specialist",
        "Clinical Data Analyst",
        "Medical Records Administrator",
        "Health Operations Manager",
    ],
}

DEGREE_MAJORS: Dict[str, List[str]] = {
    "Software Engineering": ["Computer Science", "Software Engineering", "Computer Engineering", "Information Technology"],
    "Data Science": ["Data Science", "Computer Science", "Statistics", "Applied Mathematics", "Computational Science"],
    "DevOps": ["Information Technology", "Computer Science", "Computer Networks", "Cybersecurity", "Systems Engineering"],
    "Product Management": ["Business Administration", "Computer Science", "Management Information Systems", "Economics", "Engineering"],
    "Design": ["Graphic Design", "Human-Computer Interaction (HCI)", "Interaction Design", "Digital Media", "Fine Arts"],
    "Marketing": ["Marketing", "Communications", "Business Administration", "Public Relations", "Media Studies"],
    "Finance": ["Finance", "Accounting", "Economics", "Financial Engineering", "Business Analytics"],
    "HR": ["Human Resources Management", "Organizational Psychology", "Business Administration", "Psychology"],
    "Sales": ["Business Administration", "Marketing", "Communications", "Economics", "Public Relations"],
    "Healthcare": ["Health Informatics", "Public Health", "Biology", "Nursing", "Biomedical Sciences", "Health Administration"],
}

UNIVERSITIES: List[str] = [
    "Stanford University",
    "University of California, Berkeley",
    "Carnegie Mellon University",
    "University of Washington",
    "University of Texas at Austin",
    "University of Michigan",
    "Georgia Institute of Technology",
    "Purdue University",
    "Boston University",
    "New York University",
    "University of Illinois Urbana-Champaign",
    "Pennsylvania State University",
    "University of Southern California",
    "Cornell University",
    "Northwestern University",
    "Arizona State University",
    "Ohio State University",
    "University of Florida",
    "University of Wisconsin-Madison",
    "Rutgers University",
]

COMPANIES: List[str] = [
    "Apex Global Solutions",
    "Nexus Cloud Technologies",
    "Vanguard Innovations",
    "Horizon Digital Systems",
    "Pinnacle Software Labs",
    "Synergy Analytics",
    "Beacon Financial Group",
    "Sterling Health Informatics",
    "BlueWave Media Group",
    "Starlight Commerce",
    "Summit Tech Ventures",
    "Crestview Capital",
    "Catalyst Health Solutions",
    "Nova Enterprise Services",
    "Elevate Digital Partners",
    "Aura Interactive",
    "Velocity Global Labs",
    "Pulse Marketing Partners",
    "Strata Systems",
    "OmniTech Industries",
]

CERTIFICATIONS: Dict[str, List[str]] = {
    "Software Engineering": [
        "AWS Certified Solutions Architect",
        "Oracle Certified Professional: Java SE Developer",
        "Certified Kubernetes Application Developer (CKAD)",
        "Meta Front-End Developer Professional Certificate",
    ],
    "Data Science": [
        "TensorFlow Developer Certificate",
        "AWS Certified Machine Learning - Specialty",
        "Google Data Analytics Professional Certificate",
        "IBM Data Science Professional Certificate",
    ],
    "DevOps": [
        "Certified Kubernetes Administrator (CKA)",
        "HashiCorp Certified: Terraform Associate",
        "AWS Certified DevOps Engineer - Professional",
        "Red Hat Certified System Administrator (RHCSA)",
    ],
    "Product Management": [
        "Certified Scrum Product Owner (CSPO)",
        "Professional Scrum Master (PSM I)",
        "Pragmatic Institute Certified (PMC-III)",
        "AIPMM Certified Product Manager (CPM)",
    ],
    "Design": [
        "Nielsen Norman Group UX Master Certified",
        "Google UX Design Professional Certificate",
        "Interaction Design Foundation (IxDF) Specialist",
        "Adobe Certified Professional in Visual Design",
    ],
    "Marketing": [
        "Google Ads Search Certification",
        "HubSpot Inbound Marketing Certified",
        "Meta Certified Digital Marketing Associate",
        "Google Analytics Individual Qualification (GAIQ)",
    ],
    "Finance": [
        "Chartered Financial Analyst (CFA) Level I",
        "Certified Public Accountant (CPA)",
        "Financial Modeling & Valuation Analyst (FMVA)",
        "Chartered Alternative Investment Analyst (CAIA)",
    ],
    "HR": [
        "SHRM Certified Professional (SHRM-CP)",
        "Professional in Human Resources (PHR)",
        "Associate Professional in Human Resources (aPHR)",
        "Talent Acquisition Strategist (TAS)",
    ],
    "Sales": [
        "Salesforce Certified Administrator",
        "Certified Professional Sales Person (CPSP)",
        "HubSpot Inbound Sales Certified",
        "MEDDPICC Master Sales Certificate",
    ],
    "Healthcare": [
        "Certified Clinical Research Professional (CCRP)",
        "Certified Health Data Analyst (CHDA)",
        "Registered Health Information Administrator (RHIA)",
        "Certified Associate in Healthcare Information & Management Systems (CAHIMS)",
    ],
}

FIRST_NAMES: List[str] = [
    "Alex", "Jordan", "Taylor", "Morgan", "Sam", "Chris", "Pat", "Devon", "Casey", "Riley",
    "Avery", "Cameron", "Jesse", "Jamie", "Logan", "Kendall", "Dakota", "Reese", "Skyler", "Rowan",
    "Elena", "Marcus", "Priya", "Carlos", "Amina", "Chen", "Liam", "Sophia", "David", "Zara",
    "Ethan", "Maya", "Noah", "Olivia", "Lucas", "Ananya", "Mateo", "Fatima", "Hiroshi", "Chloe"
]

LAST_NAMES: List[str] = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez",
    "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
    "Patel", "Sharma", "Tanaka", "Kim", "Nguyen", "Kowalski", "O'Connor", "Dubois", "Mendoza", "Al-Mansoor"
]

LOCATIONS: List[str] = [
    "San Francisco, CA", "New York, NY", "Austin, TX", "Seattle, WA", "Boston, MA",
    "Chicago, IL", "Denver, CO", "Atlanta, GA", "San Jose, CA", "Remote / Anywhere in US",
    "Raleigh, NC", "San Diego, CA", "Dallas, TX", "Philadelphia, PA", "Minneapolis, MN"
]


# ============================================================================
# 2. DATA STRUCTURES
# ============================================================================

@dataclass
class CandidateProfile:
    name: str
    email: str
    phone: str
    location: str
    category: str
    experience_years: int
    education_level: str
    education_field: str
    university: str
    canonical_skills: List[str]
    displayed_skills: List[str]
    certifications: List[str]
    include_certifications: bool
    include_summary: bool


@dataclass
class JobPosting:
    title: str
    company: str
    location: str
    category: str
    required_experience: int
    required_education: str
    required_canonical_skills: List[str]
    required_displayed_skills: List[str]
    preferred_skills: List[str]


# ============================================================================
# 3. TEXT GENERATION UTILITIES
# ============================================================================

def get_synonym(skill_name: str, category: str) -> str:
    """Returns a synonym or stylistic variation of a skill name."""
    cat_skills = CATEGORY_SKILLS.get(category, {})
    if skill_name in cat_skills:
        return random.choice(cat_skills[skill_name])
    # Check other categories if not found in given category
    for cat, skills in CATEGORY_SKILLS.items():
        if skill_name in skills:
            return random.choice(skills[skill_name])
    return skill_name


def generate_candidate_experience_bullets(category: str, skills: List[str], seniority_years: int) -> List[str]:
    """Generates realistic metric-oriented bullet points tailored to domain and skills."""
    sk_sample = skills[:3] if skills else ["domain tools"]
    s1 = sk_sample[0]
    s2 = sk_sample[1] if len(sk_sample) > 1 else sk_sample[0]

    templates = {
        "Software Engineering": [
            f"Architected and deployed scalable backend services using {s1} and {s2}, reducing latency by {random.randint(20, 45)}%.",
            f"Led development of core platform microservices, improving throughput to handle {random.randint(10, 50)}M+ daily requests.",
            f"Implemented automated testing pipelines and optimized database queries, reducing deployment failures by {random.randint(25, 60)}%.",
            f"Mentored junior engineers and conducted rigorous code reviews to maintain high engineering standards.",
        ],
        "Data Science": [
            f"Designed and trained predictive ML models leveraging {s1} and {s2}, boosting recommendation accuracy by {random.randint(12, 35)}%.",
            f"Engineered high-throughput ETL data pipelines processing over {random.randint(5, 30)}TB of unstructured data weekly.",
            f"Conducted rigorous A/B experimentation and statistical hypothesis testing to validate core feature rollouts.",
            f"Presented actionable machine learning insights and executive dashboards to key cross-functional stakeholders.",
        ],
        "DevOps": [
            f"Engineered and automated multi-region cloud infrastructure using {s1} and {s2}, maintaining 99.99% uptime.",
            f"Designed end-to-end CI/CD release workflows, accelerating deployment frequency from weekly to multiple times per day.",
            f"Configured proactive monitoring, alerting, and log aggregation dashboards to reduce Mean Time to Resolution (MTTR) by {random.randint(30, 55)}%.",
            f"Hardened cloud security posture and network isolation policies across Kubernetes cluster environments.",
        ],
        "Product Management": [
            f"Spearheaded product discovery and roadmap execution for core platform, driving a {random.randint(18, 45)}% increase in user engagement.",
            f"Authored detailed PRDs, user stories, and acceptance criteria while partnering closely with engineering and design squads.",
            f"Analyzed customer behavioral analytics and conducted {random.randint(15, 40)}+ user interviews to prioritize high-impact features.",
            f"Orchestrated cross-functional go-to-market strategies that expanded quarterly recurring revenue by ${random.randint(1, 8)}M.",
        ],
        "Design": [
            f"Created responsive UI components and comprehensive design system libraries in {s1}, enhancing design-to-code velocity by {random.randint(25, 50)}%.",
            f"Executed end-to-end user research studies and usability testing sessions with {random.randint(20, 60)} participants.",
            f"Transformed complex technical workflows into intuitive wireframes, interactive prototypes, and elegant user journeys.",
            f"Collaborated daily with frontend developers to ensure pixel-perfect implementation of interaction designs.",
        ],
        "Marketing": [
            f"Managed multi-channel digital acquisition campaigns utilizing {s1} and {s2}, lowering Customer Acquisition Cost (CAC) by {random.randint(15, 38)}%.",
            f"Executed full-funnel content marketing and SEO strategies that increased organic search traffic by {random.randint(35, 120)}%.",
            f"Supervised marketing automation workflows and segmented email journeys generating {random.randint(20, 50)}k+ qualified MQLs.",
            f"Monitored key marketing KPIs and attribution modeling dashboards to optimize ad spend efficiency.",
        ],
        "Finance": [
            f"Built robust three-statement financial models and DCF valuations in {s1}, supporting ${random.randint(10, 150)}M in corporate transactions.",
            f"Spearheaded annual budgeting, rolling forecasts, and variance analysis reports presented directly to executive leadership.",
            f"Streamlined monthly financial close procedures and balance sheet reconciliations, shortening cycle time by {random.randint(2, 5)} days.",
            f"Ensured strict adherence to US GAAP accounting standards and internal risk mitigation controls.",
        ],
        "HR": [
            f"Directed full-cycle recruitment pipelines utilizing {s1}, successfully closing {random.randint(25, 80)}+ technical and corporate roles annually.",
            f"Revamped company-wide employee onboarding and engagement programs, elevating 90-day retention rates to {random.randint(88, 98)}%.",
            f"Administered HRIS configurations, compensation benchmarking, and compliance audits across multi-state workforces.",
            f"Partnered with senior leadership to design performance management frameworks and strategic talent development pathways.",
        ],
        "Sales": [
            f"Consistently exceeded enterprise sales quotas by {random.randint(105, 145)}% utilizing consultative solution selling and {s1}.",
            f"Managed a qualified enterprise deal pipeline valued at ${random.randint(3, 15)}M+, closing contracts with Fortune 500 accounts.",
            f"Executed high-volume outbound prospecting campaigns, generating {random.randint(30, 80)}+ qualified discovery meetings quarterly.",
            f"Negotiated multi-year SaaS software agreements while collaborating with legal, security, and customer success teams.",
        ],
        "Healthcare": [
            f"Coordinated {random.randint(4, 15)} concurrent clinical research protocols adhering strictly to GCP guidelines and {s1}.",
            f"Managed electronic health records (EHR) data workflows in compliance with HIPAA data privacy standards.",
            f"Supervised patient recruitment, informed consent documentation, and regulatory audit submissions with zero critical findings.",
            f"Analyzed clinical trial outcomes and patient registry metrics to support biostatistical reporting for principal investigators.",
        ],
    }
    return templates.get(category, templates["Software Engineering"])


def build_resume_text(cand: CandidateProfile) -> str:
    """Builds a realistic multi-paragraph resume with authentic structure."""
    lines: List[str] = []

    # Header
    lines.append(f"{cand.name.upper()}")
    lines.append(f"{cand.location} | {cand.phone} | {cand.email}")
    lines.append(f"LinkedIn: linkedin.com/in/{cand.name.lower().replace(' ', '')} | Portfolio: github.com/{cand.name.lower().replace(' ', '')}")
    lines.append("")

    # Professional Summary (included in 90% of resumes)
    if cand.include_summary:
        lines.append("PROFESSIONAL SUMMARY")
        lines.append("-" * 40)
        years_desc = f"{cand.experience_years}+ years" if cand.experience_years > 0 else "entry-level"
        skill_highlight = ", ".join(cand.displayed_skills[:4])
        lines.append(
            f"Results-driven and detail-oriented professional with {years_desc} of experience in {cand.category}. "
            f"Proven expertise in {skill_highlight}. Demonstrated success in optimizing cross-functional workflows, "
            f"executing high-impact initiatives, and delivering scalable business value in dynamic organizational environments."
        )
        lines.append("")

    # Technical Skills Section
    lines.append("CORE COMPETENCIES & TECHNICAL SKILLS")
    lines.append("-" * 40)
    skills_chunk = ", ".join(cand.displayed_skills)
    lines.append(f"Skills & Methodologies: {skills_chunk}")
    lines.append("")

    # Work Experience Section
    lines.append("PROFESSIONAL EXPERIENCE")
    lines.append("-" * 40)

    if cand.experience_years == 0:
        # Entry level / internship / academic project experience
        company = random.choice(COMPANIES)
        lines.append(f"{company} | Junior Associate / Project Intern")
        lines.append("June 2025 - Present | " + cand.location)
        bullets = generate_candidate_experience_bullets(cand.category, cand.displayed_skills, 0)
        for b in bullets[:3]:
            lines.append(f"  * {b}")
        lines.append("")
    else:
        # Determine number of past positions based on years of experience
        num_roles = 1 if cand.experience_years <= 2 else (2 if cand.experience_years <= 5 else 3)
        current_year = 2026
        years_left = cand.experience_years

        for r_idx in range(num_roles):
            role_years = max(1, years_left // (num_roles - r_idx))
            start_yr = current_year - role_years
            end_desc = "Present" if r_idx == 0 else str(current_year)
            current_year = start_yr

            company = COMPANIES[(hash(cand.name) + r_idx * 5) % len(COMPANIES)]
            titles_pool = JOB_TITLES.get(cand.category, ["Specialist"])
            title = titles_pool[r_idx % len(titles_pool)]
            if r_idx > 0 and "Senior" in title:
                title = title.replace("Senior ", "")

            lines.append(f"{company} | {title}")
            lines.append(f"{start_yr} - {end_desc} | {cand.location}")
            bullets = generate_candidate_experience_bullets(cand.category, cand.displayed_skills, cand.experience_years)
            for b in bullets[:3]:
                lines.append(f"  * {b}")
            lines.append("")

    # Education Section
    lines.append("EDUCATION")
    lines.append("-" * 40)
    grad_year = 2026 - max(1, cand.experience_years)
    lines.append(f"{cand.education_level} in {cand.education_field}")
    lines.append(f"{cand.university} | Graduated {grad_year}")
    lines.append("")

    # Certifications Section (probabilistically included)
    if cand.include_certifications and cand.certifications:
        lines.append("CERTIFICATIONS & LICENSES")
        lines.append("-" * 40)
        for cert in cand.certifications:
            lines.append(f"  * {cert}")
        lines.append("")

    return "\n".join(lines).strip()


def build_job_description_text(job: JobPosting) -> str:
    """Builds a realistic multi-paragraph job posting description."""
    lines: List[str] = []

    # Title & Header
    lines.append(f"JOB TITLE: {job.title}")
    lines.append(f"COMPANY: {job.company}")
    lines.append(f"LOCATION: {job.location}")
    lines.append("EMPLOYMENT TYPE: Full-time | Regular")
    lines.append("")

    # About the Role
    lines.append("ABOUT THE OPPORTUNITY")
    lines.append("-" * 40)
    lines.append(
        f"{job.company} is seeking an exceptional and highly motivated {job.title} to join our growing team. "
        f"In this role, you will be instrumental in executing strategic initiatives within our {job.category} division. "
        f"The ideal candidate brings deep domain knowledge, a collaborative mindset, and proven experience executing "
        f"complex projects with excellence."
    )
    lines.append("")

    # Key Responsibilities
    lines.append("KEY RESPONSIBILITIES")
    lines.append("-" * 40)
    req_bullets = generate_candidate_experience_bullets(job.category, job.required_displayed_skills, job.required_experience)
    for b in req_bullets:
        lines.append(f"  * {b}")
    lines.append("  * Collaborate with cross-functional team leaders to drive business impact and ensure operational excellence.")
    lines.append("  * Champion best practices, continuous learning, and process improvements across the organization.")
    lines.append("")

    # Qualifications & Requirements
    lines.append("QUALIFICATIONS & REQUIREMENTS")
    lines.append("-" * 40)
    lines.append(f"  * Experience: Minimum {job.required_experience} years of hands-on professional experience in {job.category} or related fields.")
    lines.append(f"  * Education: Minimum {job.required_education} degree in a relevant quantitative or domain discipline.")
    lines.append(f"  * Core Technical Skills: Expertise in {', '.join(job.required_displayed_skills)}.")
    lines.append("  * Strong problem-solving aptitude, excellent written and verbal communication skills, and self-starter initiative.")
    lines.append("")

    # Preferred / Nice-to-Have
    lines.append("PREFERRED QUALIFICATIONS")
    lines.append("-" * 40)
    if job.preferred_skills:
        lines.append(f"  * Familiarity with additional industry tools such as {', '.join(job.preferred_skills)}.")
    lines.append(f"  * Experience working in high-growth, agile environments delivering customer-facing solutions.")
    lines.append("")

    # Benefits
    lines.append("WHAT WE OFFER")
    lines.append("-" * 40)
    lines.append("  * Competitive base salary with comprehensive annual performance bonus and equity packages.")
    lines.append("  * Comprehensive medical, dental, and vision health coverage for employees and dependents.")
    lines.append("  * 401(k) matching plan, flexible paid time off (PTO), and continuous learning & development stipends.")

    return "\n".join(lines).strip()


# ============================================================================
# 4. SUITABILITY SCORING ENGINE
# ============================================================================

def is_field_relevant(candidate_field: str, job_category: str) -> bool:
    """Checks if the candidate's degree major aligns with the job category."""
    relevant_fields = DEGREE_MAJORS.get(job_category, [])
    return candidate_field in relevant_fields


def compute_suitability(
    candidate: CandidateProfile,
    job: JobPosting,
    rng: np.random.Generator
) -> Tuple[float, str, float, float, float, float]:
    """
    Computes ground truth suitability score and assigns suitability label.

    Score weights:
    - Skill overlap: 40%
    - Experience match: 25%
    - Education match: 15%
    - Domain relevance: 20%
    - Gaussian noise (std=5) added to prevent data leakage

    Labels:
    - 'Suitable' (score >= 60)
    - 'Partially Suitable' (30 <= score < 60)
    - 'Unsuitable' (score < 30)
    """
    # 1. Skill Overlap (40% weight)
    req_canon = set(job.required_canonical_skills)
    cand_canon = set(candidate.canonical_skills)
    if req_canon:
        matched_skills = req_canon & cand_canon
        skill_ratio = len(matched_skills) / len(req_canon)
    else:
        skill_ratio = 1.0
    skill_score = skill_ratio * 100.0

    # 2. Experience Match (25% weight)
    req_exp = job.required_experience
    cand_exp = candidate.experience_years

    if req_exp == 0:
        exp_score = 100.0
    elif cand_exp >= req_exp:
        excess = cand_exp - req_exp
        if excess <= 4:
            exp_score = 100.0
        else:
            # Slight penalty for significant overqualification
            exp_score = max(70.0, 100.0 - (excess - 4) * 3.0)
    else:
        # Underqualified
        ratio = cand_exp / req_exp
        exp_score = max(0.0, ratio * 90.0)

    # 3. Education Match (15% weight)
    req_rank = EDU_RANKS.get(job.required_education, 2)
    cand_rank = EDU_RANKS.get(candidate.education_level, 2)

    if cand_rank >= req_rank:
        edu_score = 100.0 if cand_rank > req_rank else 95.0
        # Field alignment penalty if degree field is completely unrelated
        if not is_field_relevant(candidate.education_field, job.category):
            edu_score = max(50.0, edu_score - 20.0)
    else:
        diff = req_rank - cand_rank
        if diff == 1:
            edu_score = 65.0
        elif diff == 2:
            edu_score = 35.0
        else:
            edu_score = 15.0

    # 4. Domain Relevance (20% weight)
    if candidate.category == job.category:
        domain_score = 100.0
    else:
        domain_score = DOMAIN_ADJACENCY.get((candidate.category, job.category), 15.0)

    # Weighted composite score
    base_score = (
        0.40 * skill_score +
        0.25 * exp_score +
        0.15 * edu_score +
        0.20 * domain_score
    )

    # Add Gaussian noise (std=5) to prevent artificial data leakage
    noise = float(rng.normal(loc=0.0, scale=5.0))
    final_score = float(np.clip(base_score + noise, 0.0, 100.0))
    true_score = round(final_score, 1)

    # Label assignment
    if true_score >= 60.0:
        label = "Suitable"
    elif true_score >= 30.0:
        label = "Partially Suitable"
    else:
        label = "Unsuitable"

    return true_score, label, skill_score, exp_score, edu_score, domain_score


# ============================================================================
# 5. DATASET GENERATOR ENGINE
# ============================================================================

class DatasetGenerator:
    """
    Orchestrates the generation of high-quality resume-job pairs
    ensuring balanced representation across categories and suitability labels.
    """

    def __init__(self, num_samples: int = 2500, random_seed: int = 42):
        self.num_samples = num_samples
        self.seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        random.seed(random_seed)

    def _generate_job_posting(self, category: str) -> JobPosting:
        """Generates a random job posting in the specified category."""
        title = random.choice(JOB_TITLES[category])
        company = random.choice(COMPANIES)
        location = random.choice(LOCATIONS)

        # Experience requirement based on title seniority
        if any(w in title for w in ["Junior", "Associate", "Coordinator", "Representative"]):
            req_exp = random.choice([0, 1, 2])
            req_edu = random.choice(["Bachelor's", "Associate Degree"])
        elif any(w in title for w in ["Senior", "Lead", "Principal", "Director", "Manager"]):
            req_exp = random.choice([5, 6, 7, 8, 10])
            req_edu = random.choice(["Bachelor's", "Master's"])
        else:
            req_exp = random.choice([2, 3, 4, 5])
            req_edu = random.choice(["Bachelor's", "Master's"])

        if category == "Data Science" and random.random() < 0.25:
            req_edu = "Master's"

        # Select required skills (4 to 7 skills)
        available_skills = list(CATEGORY_SKILLS[category].keys())
        k_req = min(len(available_skills), random.randint(4, 7))
        req_canonical = random.sample(available_skills, k=k_req)
        req_displayed = [get_synonym(s, category) for s in req_canonical]

        # Preferred skills (1 to 3 additional skills)
        remaining = [s for s in available_skills if s not in req_canonical]
        pref_canonical = random.sample(remaining, k=min(len(remaining), random.randint(1, 3)))
        pref_displayed = [get_synonym(s, category) for s in pref_canonical]

        return JobPosting(
            title=title,
            company=company,
            location=location,
            category=category,
            required_experience=req_exp,
            required_education=req_edu,
            required_canonical_skills=req_canonical,
            required_displayed_skills=req_displayed,
            preferred_skills=pref_displayed,
        )

    def _generate_candidate(self, job: JobPosting, archetype: str) -> CandidateProfile:
        """
        Generates a candidate profile tailored to the job and archetype:
        - 'high_fit': Same category, high skill overlap, aligned experience & education (targets 'Suitable')
        - 'partial_fit': Same or adjacent category, partial skill overlap or slight underqualification (targets 'Partially Suitable')
        - 'low_fit': Cross-category mismatch or severe underqualification (targets 'Unsuitable')
        """
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        email = f"{name.lower().replace(' ', '.')}{random.randint(10, 999)}@email.com"
        phone = f"({random.randint(200, 999)}) {random.randint(200, 999)}-{random.randint(1000, 9999)}"
        location = random.choice(LOCATIONS)
        university = random.choice(UNIVERSITIES)

        # Missing information variation flags
        include_certifications = random.random() > 0.20  # 20% resumes lack certifications section
        include_summary = random.random() > 0.10         # 10% resumes skip summary

        if archetype == "high_fit":
            candidate_category = job.category
            # 80-100% of required skills present
            num_matched = max(1, int(len(job.required_canonical_skills) * random.uniform(0.80, 1.0)))
            matched_skills = random.sample(job.required_canonical_skills, k=num_matched)

            # Plus 2-5 other domain skills
            domain_pool = list(CATEGORY_SKILLS[candidate_category].keys())
            extra_pool = [s for s in domain_pool if s not in matched_skills]
            extra_skills = random.sample(extra_pool, k=min(len(extra_pool), random.randint(2, 5)))
            candidate_canonical = matched_skills + extra_skills

            # Experience matches or slightly exceeds requirement
            candidate_exp = max(0, job.required_experience + random.randint(0, 4))

            # Education matches or exceeds requirement
            job_rank = EDU_RANKS[job.required_education]
            if job_rank <= 2:
                cand_edu = random.choice(["Bachelor's", "Master's"])
            else:
                cand_edu = random.choice(["Master's", "Ph.D."])

            field_pool = DEGREE_MAJORS.get(candidate_category, ["General Studies"])
            cand_field = random.choice(field_pool)

        elif archetype == "partial_fit":
            # Two sub-cases:
            # 1. Same domain with moderate skill gap / experience deficit (50%)
            # 2. Adjacent domain with partial transferable skills (50%)
            if random.random() < 0.50:
                candidate_category = job.category
                # 20% - 45% of required skills present
                k_min = 1
                k_max = max(1, int(len(job.required_canonical_skills) * 0.45))
                num_matched = random.randint(k_min, k_max)
                matched_skills = random.sample(job.required_canonical_skills, k=num_matched)
                domain_pool = list(CATEGORY_SKILLS[candidate_category].keys())
                extra_pool = [s for s in domain_pool if s not in matched_skills]
                extra_skills = random.sample(extra_pool, k=min(len(extra_pool), random.randint(2, 4)))
                candidate_canonical = matched_skills + extra_skills

                # Experience deficit: candidate has 30% - 65% of required experience
                if job.required_experience > 1:
                    candidate_exp = max(0, int(job.required_experience * random.uniform(0.25, 0.65)))
                else:
                    candidate_exp = random.choice([0, 1])

                cand_edu = random.choice(["Associate Degree", "Bachelor's"])
                field_pool = DEGREE_MAJORS.get(candidate_category, ["Business"])
                cand_field = random.choice(field_pool)
            else:
                # Adjacent category with partial transferable skills
                adjacent_cats = [
                    cat2 for (cat1, cat2), score in DOMAIN_ADJACENCY.items()
                    if cat1 == job.category and score >= 45.0
                ]
                candidate_category = random.choice(adjacent_cats) if adjacent_cats else job.category

                # Transferable skills overlap (1 to 2 skills)
                overlap_skills = [
                    s for s in job.required_canonical_skills
                    if s in CATEGORY_SKILLS.get(candidate_category, {})
                ]
                chosen_overlap = random.sample(overlap_skills, k=min(len(overlap_skills), random.randint(1, 2))) if overlap_skills else []
                other_skills = random.sample(
                    list(CATEGORY_SKILLS[candidate_category].keys()),
                    k=min(len(CATEGORY_SKILLS[candidate_category]), random.randint(3, 5))
                )
                candidate_canonical = list(set(chosen_overlap + other_skills))
                candidate_exp = max(0, job.required_experience + random.randint(-2, 1))
                cand_edu = random.choice(["Associate Degree", "Bachelor's", "Master's"])
                field_pool = DEGREE_MAJORS.get(candidate_category, ["General Studies"])
                cand_field = random.choice(field_pool)

        else:  # 'low_fit' (Unsuitable archetype)
            # 75% completely unrelated domain, 25% severe underqualification in same domain
            if random.random() < 0.75:
                # Choose unrelated category
                unrelated_cats = [
                    c for c in CATEGORIES
                    if c != job.category and DOMAIN_ADJACENCY.get((c, job.category), 0.0) < 40.0
                ]
                candidate_category = random.choice(unrelated_cats) if unrelated_cats else random.choice(CATEGORIES)
                cand_pool = list(CATEGORY_SKILLS[candidate_category].keys())
                candidate_canonical = random.sample(cand_pool, k=min(len(cand_pool), random.randint(3, 6)))

                # Career switcher or entry applicant with no relevant domain tenure
                candidate_exp = random.choice([0, 1, 2])
                cand_edu = random.choice(["High School", "Associate Degree", "Bachelor's"])
                field_pool = DEGREE_MAJORS.get(candidate_category, ["Liberal Arts"])
                cand_field = random.choice(field_pool)
            else:
                # Same category but severe underqualification (0-1 yrs exp for senior role, missing 80% skills)
                candidate_category = job.category
                domain_pool = list(CATEGORY_SKILLS[candidate_category].keys())
                # Only 0 or 1 required skill matched
                matched_skills = random.sample(job.required_canonical_skills, k=min(len(job.required_canonical_skills), random.choice([0, 1])))
                other_pool = [s for s in domain_pool if s not in job.required_canonical_skills]
                extra_skills = random.sample(other_pool, k=min(len(other_pool), random.randint(1, 3))) if other_pool else []
                candidate_canonical = matched_skills + extra_skills

                candidate_exp = 0  # Entry level applying for senior/lead
                cand_edu = random.choice(["High School", "Associate Degree"])
                cand_field = random.choice(["General Studies", "Undeclared", "Humanities"])

        # Create displayed skills with synonyms
        displayed_skills = [get_synonym(s, candidate_category) for s in candidate_canonical]

        # Certifications
        cert_pool = CERTIFICATIONS.get(candidate_category, [])
        cand_certs = random.sample(cert_pool, k=min(len(cert_pool), random.randint(1, 2))) if cert_pool else []

        return CandidateProfile(
            name=name,
            email=email,
            phone=phone,
            location=location,
            category=candidate_category,
            experience_years=candidate_exp,
            education_level=cand_edu,
            education_field=cand_field,
            university=university,
            canonical_skills=candidate_canonical,
            displayed_skills=displayed_skills,
            certifications=cand_certs,
            include_certifications=include_certifications,
            include_summary=include_summary,
        )

    def generate(self) -> pd.DataFrame:
        """
        Generates the full dataset of resume-job pairs with realistic attributes,
        texts, ground truth suitability scores, and labels.
        """
        records: List[Dict] = []

        # Archetype proportions designed to achieve balanced suitability categories
        # ~35% high_fit (targets Suitable), ~38% partial_fit (targets Partially Suitable), ~27% low_fit (targets Unsuitable)
        archetypes = ["high_fit", "partial_fit", "low_fit"]
        archetype_weights = [0.35, 0.38, 0.27]

        samples_per_category = self.num_samples // len(CATEGORIES)
        remainder = self.num_samples % len(CATEGORIES)

        sample_idx = 0
        for cat_i, category in enumerate(CATEGORIES):
            cat_count = samples_per_category + (1 if cat_i < remainder else 0)

            for _ in range(cat_count):
                archetype = self.rng.choice(archetypes, p=archetype_weights)
                job = self._generate_job_posting(category)
                candidate = self._generate_candidate(job, archetype)

                true_score, label, s_score, e_score, ed_score, d_score = compute_suitability(
                    candidate, job, self.rng
                )

                resume_text = build_resume_text(candidate)
                job_desc_text = build_job_description_text(job)

                records.append({
                    "resume_text": resume_text,
                    "job_description": job_desc_text,
                    "true_score": true_score,
                    "suitability_label": label,
                    "job_category": job.category,
                    "required_skills": ", ".join(job.required_displayed_skills),
                    "candidate_skills": ", ".join(candidate.displayed_skills),
                    "required_experience": job.required_experience,
                    "candidate_experience": candidate.experience_years,
                    "required_education": job.required_education,
                    "candidate_education": candidate.education_level,
                })
                sample_idx += 1

        df = pd.DataFrame(records)
        # Shuffle dataset
        df = df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        return df


# ============================================================================
# 6. STATISTICAL REPORTING UTILITIES
# ============================================================================

def print_dataset_statistics(df: pd.DataFrame) -> None:
    """Prints comprehensive statistics and sanity checks for the generated dataset."""
    total = len(df)
    print("=" * 80)
    print("RESUME-JOB MATCHING DATASET GENERATION SUMMARY")
    print("=" * 80)
    print(f"Total Records Generated: {total:,}")
    print()

    print("-" * 80)
    print("1. SUITABILITY LABEL DISTRIBUTION")
    print("-" * 80)
    label_counts = df["suitability_label"].value_counts()
    for label, count in label_counts.items():
        pct = (count / total) * 100
        print(f"  * {label:<20}: {count:>5} ({pct:>5.1f}%)")
    print()

    print("-" * 80)
    print("2. JOB CATEGORY DISTRIBUTION")
    print("-" * 80)
    cat_counts = df["job_category"].value_counts()
    for cat, count in cat_counts.items():
        pct = (count / total) * 100
        print(f"  * {cat:<24}: {count:>5} ({pct:>5.1f}%)")
    print()

    print("-" * 80)
    print("3. GROUND TRUTH SCORE DISTRIBUTION (0 - 100)")
    print("-" * 80)
    scores = df["true_score"]
    print(f"  * Mean Score   : {scores.mean():.2f}")
    print(f"  * Std Dev      : {scores.std():.2f}")
    print(f"  * Median Score : {scores.median():.2f}")
    print(f"  * Min Score    : {scores.min():.2f}")
    print(f"  * Max Score    : {scores.max():.2f}")
    print(f"  * 25th %ile    : {scores.quantile(0.25):.2f}")
    print(f"  * 75th %ile    : {scores.quantile(0.75):.2f}")
    print()

    print("-" * 80)
    print("4. AVERAGE SCORE BY SUITABILITY LABEL")
    print("-" * 80)
    label_group = df.groupby("suitability_label")["true_score"].agg(["count", "mean", "std", "min", "max"])
    print(label_group.to_string())
    print()

    print("-" * 80)
    print("5. AVERAGE SCORE BY JOB CATEGORY")
    print("-" * 80)
    cat_group = df.groupby("job_category")["true_score"].agg(["count", "mean", "std"])
    print(cat_group.to_string())
    print()

    print("-" * 80)
    print("6. SAMPLE RECORD PREVIEW (ROW 0)")
    print("-" * 80)
    sample = df.iloc[0]
    print(f"Job Category        : {sample['job_category']}")
    print(f"Required Experience : {sample['required_experience']} yrs")
    print(f"Candidate Experience: {sample['candidate_experience']} yrs")
    print(f"Required Education  : {sample['required_education']}")
    print(f"Candidate Education : {sample['candidate_education']}")
    print(f"Required Skills     : {sample['required_skills']}")
    print(f"Candidate Skills    : {sample['candidate_skills']}")
    print(f"Suitability Label   : {sample['suitability_label']}")
    print(f"True Score          : {sample['true_score']}")
    print("\n--- Resume Snippet (First 350 chars) ---")
    print(sample["resume_text"][:350] + "...\n")
    print("--- Job Description Snippet (First 350 chars) ---")
    print(sample["job_description"][:350] + "...\n")
    print("=" * 80)


# ============================================================================
# 7. MAIN ENTRYPOINT
# ============================================================================

def main():
    """Generates synthetic dataset and saves to CSV."""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(data_dir, "dataset.csv")

    print(f"[*] Initializing dataset generation (2500 samples across 10 categories)...")
    generator = DatasetGenerator(num_samples=2500, random_seed=42)
    df = generator.generate()

    print(f"[*] Saving dataset to: {output_path}")
    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[+] Successfully saved {len(df)} records to {output_path}")
    print(f"[+] File size: {os.path.getsize(output_path) / (1024 * 1024):.2f} MB\n")

    print_dataset_statistics(df)


if __name__ == "__main__":
    main()
