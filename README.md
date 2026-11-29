# Intelligent Resume-Job Suitability Matcher
### Machine Learning Engine for Candidate-Job Relevance Screening & Diagnostic Explanation

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![Streamlit UI](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](#)

---

## 1. Project Overview

The **Intelligent Resume-Job Suitability Matcher** is an end-to-end machine learning system developed for the **CampusPe AI/ML Technical Assessment**. The solution evaluates unstructured candidate resumes against technical job descriptions, outputting a calibrated matching score ($0–100$), discrete suitability classifications (`Suitable`, `Partially Suitable`, `Unsuitable`), and granular diagnostic assessments including matched skills, missing mandatory requirements, experience alignment, and qualification compliance.

It doesn't call an external LLM. It extracts 17 hand-built features (skill overlap from a skill list plus an alias table, regex-parsed experience and education, word-level TF-IDF similarity, keyword and domain overlap), then scores them with a scikit-learn model. `train.py` compares Ridge, Random Forest, Gradient Boosting (or XGBoost if installed) and SVR and keeps the best; on the current dataset that's Random Forest. A `predict()` call takes about 45 ms (median, measured on 200 dataset rows), has no API cost, and gives the same result every time.

---

## 2. System Architecture

The pipeline processes raw, unstructured documents through hierarchical feature extraction, feeds engineered multi-modal representations into trained ensemble models, and outputs structured, JSON-serializable diagnostic explanations:

```mermaid
graph TD
    %% Inputs
    subgraph Ingestion ["1. Document Ingestion"]
        R_PDF["Resume PDF Upload"] -->|PyPDF2 Extraction| R_TXT["Raw Resume Text"]
        R_MAN["Resume Text Entry"] --> R_TXT
        JD_IN["Job Description Text"] --> JD_TXT["Raw JD Text"]
    end

    %% Preprocessing & Feature Engineering
    subgraph Preprocessing ["2. NLP & Feature Engineering Pipeline"]
        R_TXT --> CLN_R["Regex Normalization & Section Tokenization"]
        JD_TXT --> CLN_J["Requirement Extraction & Role Parsing"]
        
        CLN_R & CLN_J --> SKILL_ENG["Skill Match Engine<br/>(Skill List + Alias Table)"]
        CLN_R & CLN_J --> EXP_ENG["Experience Extractor<br/>(Regex Parser & Ratio Analysis)"]
        CLN_R & CLN_J --> EDU_ENG["Education Classifier<br/>(Degree Hierarchy Alignment)"]
        CLN_R & CLN_J --> TFIDF_ENG["Word 1-2 Gram TF-IDF<br/>(Cosine Similarity)"]
        
        SKILL_ENG --> FEAT_VEC["17-Feature Vector"]
        EXP_ENG --> FEAT_VEC
        EDU_ENG --> FEAT_VEC
        TFIDF_ENG --> FEAT_VEC
    end

    %% Machine Learning Inference
    subgraph Inference ["3. ML Inference Engine"]
        FEAT_VEC --> REG_MODEL["Best of Ridge / Random Forest / Gradient Boosting / SVR<br/>(Matching Score 0-100)"]
        REG_MODEL --> CLS_MODEL["Score Cut-offs<br/>(>= 60 Suitable, >= 30 Partially Suitable)"]
    end

    %% Explanation & Diagnostics
    subgraph Output ["4. Explanation & UI Presentation"]
        REG_MODEL --> SCORE["Calibrated Match Score (0-100)"]
        CLS_MODEL --> SUIT["Suitability Tier<br/>(Suitable / Partially Suitable / Unsuitable)"]
        
        SCORE & SUIT & SKILL_ENG & EXP_ENG & EDU_ENG --> EXPLANATION["Rule-Based Explanation Text"]
        EXPLANATION --> JSON_API["JSON-Serializable predict() API"]
        EXPLANATION --> UI["Interactive Streamlit Web Dashboard"]
    end

    %% Styling
    classDef inputStyle fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef prepStyle fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef inferStyle fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    classDef outStyle fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;

    class R_PDF,R_MAN,JD_IN,R_TXT,JD_TXT inputStyle;
    class CLN_R,CLN_J,SKILL_ENG,EXP_ENG,EDU_ENG,TFIDF_ENG,FEAT_VEC prepStyle;
    class REG_MODEL,CLS_MODEL inferStyle;
    class SCORE,SUIT,EXPLANATION,JSON_API,UI outStyle;
```

---

## 3. Key Features

- **Multi-Factor Scoring (0–100):** Continuously scores applicant alignment using non-linear combinations of mandatory skill coverage, optional skill affinity, experience delta, education tier, and textual coherence.
- **Three-Tier Suitability Categorization:**
  - `Suitable` ($\ge 80$): Complete coverage of mandatory technologies, meets or exceeds experience requirements.
  - `Partially Suitable` ($50–79$): Solid technical background with addressable skill gaps or minor experience deficits.
  - `Unsuitable` ($< 50$): Significant shortfall in mandatory criteria, severe experience deficit, or domain mismatch.
- **Mandatory vs. Optional Skill Disambiguation:** Asymmetrically penalizes missing core mandatory skills while awarding proportional bonus points for secondary/preferred tools.
- **Skill aliases:** An alias table in `src/utils.py` maps common variants to one name ("K8s" → "Kubernetes", "Postgres" → "PostgreSQL", "ReactJS" → "React", "EHR" → "Electronic Health Records"). There's no fuzzy matching, so typos and variants that aren't in the table are missed.
- **Experience Gap & Seniority Modeling:** Extracts years of experience and checks against minimum job requirements, penalizing seniority deficits while rewarding matching career trajectories.
- **Interpretability & Diagnostic Explanations:** Deconstructs every prediction into matched skills, missing mandatory criteria, experience assessment, education match status, and an intuitive textual explanation.
- **Zero Paid API Dependencies:** 100% open-source, local execution running on standard scikit-learn, numpy, pandas, and PyPDF2. Operates entirely offline without privacy risks or API rate limits.
- **Interactive Streamlit Web Dashboard:** Upload PDF resumes or paste plain text, enter job descriptions, inspect dynamic score gauges, review skill gap badges, and examine detailed diagnostic breakdowns.

---

## 4. Project Structure

```
campuspe-resume-matcher/
├── analysis/
│   ├── critical_thinking.md       # In-depth architectural analysis across all 6 research questions
│   └── model_comparison.md        # Generated benchmark comparison report
├── data/
│   ├── generate_dataset.py        # Probabilistic dataset generator with controlled distributions
│   └── dataset.csv                # Synthesized resume-job benchmark dataset
├── models/
│   ├── best_model.joblib          # Trained primary ML model
│   └── model_info.json            # Model metadata, features, and test metrics
├── plots/                         # Evaluation artifacts (confusion matrices, residual curves, feature importances)
├── src/
│   ├── __init__.py
│   ├── evaluation.py              # Cross-validation, classification report, and visualization routines
│   ├── feature_extraction.py      # Skill matchers, experience parsers, and TF-IDF vectors (17 features)
│   ├── models.py                  # Linear, Random Forest, Gradient Boosting, SVR model architectures
│   ├── predict.py                 # Standalone, callable predict(resume, job_description) function
│   ├── preprocessing.py           # NLP cleaning, entity extraction, section parsing
│   └── utils.py                   # Skill database, text normalizers, degree mappings
├── app.py                         # Interactive Streamlit Web UI application
├── train.py                       # End-to-end model training, validation, and serialization pipeline
├── evaluate.py                    # Independent model evaluation, error analysis, and metric reporter
├── experiment_log.md              # Research log documenting all 6 experimental iterations
├── requirements.txt               # Production Python dependencies
└── README.md                      # Comprehensive project documentation
```

---

## 5. Setup & Installation Instructions

Follow these step-by-step instructions to set up the development environment on Windows, macOS, or Linux.

### Step 1: Clone Repository & Create Virtual Environment
```bash
# Navigate to project directory
cd campuspe-resume-matcher

# Create a clean Python 3.10 or 3.11 virtual environment
python -m venv venv

# Activate the virtual environment:
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Windows (cmd.exe):
.\venv\Scripts\activate.bat
# On macOS / Linux:
source venv/bin/activate
```

### Step 2: Install Dependencies
```bash
# Upgrade pip to latest version
python -m pip install --upgrade pip

# Install required dependencies
pip install -r requirements.txt
```

### Step 3: Download NLP Corpora (NLTK)
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

---

## 6. How to Generate the Dataset

To ensure reproducibility without violating privacy or scraping restrictions, a synthetic dataset generator is provided in `data/generate_dataset.py`. The generator models realistic distributions of candidate profiles across multiple technical domains (Backend, Frontend, Full Stack, Data Science / ML, DevOps / Cloud, and Mobile Development).

### Execution Command:
```bash
python data/generate_dataset.py
```

### Generation Parameters & Control:
- Generates `data/dataset.csv` containing candidate resumes, job descriptions, true suitability scores, and multi-class suitability labels.
- **Distribution Balance:** Models realistic applicant pools with controlled distributions across `Suitable`, `Partially Suitable`, and `Unsuitable` candidates.

---

## 7. How to Train and Evaluate Models

The training pipeline (`train.py`) trains baseline and advanced models, evaluates them using cross-validation and holdout sets, saves the best model to `models/best_model.joblib`, and outputs diagnostic plots to `plots/`.

### Run Model Training:
```bash
python train.py
```

### Run Detailed Evaluation & Error Analysis:
```bash
python evaluate.py
```

### Output Artifacts:
Upon completion, the pipeline:
1. Generates and serializes `models/best_model.joblib` and `models/model_info.json`.
2. Generates comprehensive markdown comparison report at `analysis/model_comparison.md`.
3. Outputs evaluation plots in `plots/`:
   - `confusion_matrix.png`: 3-class confusion matrix on the test set.
   - `actual_vs_predicted.png`: Predicted vs actual scores.
   - `residual_plot.png`: Residuals ($y - \hat{y}$) against predicted scores.
   - `feature_importance.png`: Feature importances of the chosen model.
   - `roc_curves.png`: One-vs-rest ROC curves for the three labels.

---

## 8. How to Run the Web UI

An interactive, responsive web interface built with **Streamlit** is provided in `app.py`. It supports both direct PDF resume uploads and plain text pasting.

### Launch Command:
```bash
streamlit run app.py
```
*The application will launch in your default browser at `http://localhost:8501`.*

### Web UI Features:
1. **Resume Input Modes:** Upload a PDF resume (`.pdf`) or paste raw resume text.
2. **Job Description Input:** Paste target job requisition text.
3. **Interactive Visualizations:**
   - Prominent score container displaying the matching score ($0–100$) and color-coded status badge.
   - Matched skills badges (green) vs. Missing mandatory requirements badges (red).
   - Experience Assessment comparing candidate years vs. required years with gap analysis.
   - Qualification Assessment checking degree level and certification relevance.
   - Formatted Prediction Explanation breaking down the score drivers.
   - Raw JSON output viewer for API developers.

---

## 9. How to Use the `predict()` Python API

The core inference engine is accessible via a standalone, callable Python function `predict(resume, job_description)`. It accepts plain strings or extracted text and returns a strictly **JSON-serializable Python dictionary**.

### Python Example:
```python
from src.predict import predict

# Define candidate resume text
resume_text = """
Senior Python Backend Developer with 5 years of experience in distributed systems.
Proficient in Python, Django, FastAPI, Docker, Kubernetes, PostgreSQL, and AWS.
Designed high-throughput microservices handling 20,000 requests per second.
Holds a Bachelor of Science in Computer Science.
"""

# Define job requisition
job_description = """
Position: Senior Backend Engineer
Requirements:
- 4+ years of professional backend software engineering experience.
- Strong proficiency in Python, PostgreSQL, and Docker (Mandatory).
- Hands-on experience with Kubernetes and AWS cloud deployments.
- Bachelor's degree in Computer Science or related STEM field.
"""

# Execute prediction
result = predict(resume=resume_text, job_description=job_description)

# Output results
import json
print(json.dumps(result, indent=2))
```

### JSON Response Schema:
```json
{
  "matching_score": 91.5,
  "suitability": "Suitable",
  "matched_skills": [
    "python",
    "postgresql",
    "docker",
    "kubernetes",
    "aws"
  ],
  "missing_mandatory_requirements": [],
  "experience_assessment": "Candidate has 5.0 year(s) of experience, meeting the requirement of 4.0 year(s).",
  "qualification_assessment": "Candidate's Bachelor's Degree meets or exceeds the minimum requirement of Bachelor's Degree.",
  "prediction_explanation": "Overall Suitability: Suitable (Score: 91.5/100)\n\n✅ Strong skill alignment (100% of required skills matched).\n✅ Experience requirement met or exceeded.\n✅ Education requirement satisfied.\n✅ High textual relevance between resume and job description (similarity: 0.42).\n\nKey Factors:\n  • Matched 5 skill(s): python, postgresql, docker, kubernetes, aws",
  "score_interpretation": {
    "80-100": "Strong Match — Candidate meets or exceeds most requirements.",
    "60-79": "Good Match — Candidate meets many core requirements with some gaps.",
    "40-59": "Partial Match — Candidate has some relevant skills/experience but significant gaps exist.",
    "20-39": "Weak Match — Major misalignments in skills, experience, or domain.",
    "0-19": "Poor Match — Very little overlap between candidate profile and job requirements."
  },
  "confidence_notes": [
    "Prediction made using trained ML model."
  ]
}
```

---

## 10. Dataset Documentation

### 10.1 Sources & Generation Methodology
In compliance with the assignment instructions (CampusPe does not provide training data; paid APIs prohibited; privacy compliance required), training data was generated via a controlled probabilistic synthesis pipeline (`data/generate_dataset.py`).

The generator utilizes:
- **Curated Skill Ontologies:** Comprehensive technical skill databases covering programming languages, web frameworks, databases, cloud platforms, DevOps tools, and machine learning libraries.
- **Stochastic Profile Synthesis:** Candidate profiles are synthesized across varied seniority tiers (Junior: 0–2 yrs, Mid: 3–5 yrs, Senior: 6–10 yrs, Lead: 10+ yrs) with realistic variations in bullet points, project descriptions, and academic credentials.
- **Job Requisition Templates:** Realistic job descriptions synthesized with explicit "Mandatory Requirements", "Preferred Qualifications", and experience constraints.

### 10.2 Ground-Truth Labeling Logic
Labels are assigned based on a deterministic, multi-factor rubric to establish objective ground truth:
- **Matching Score Calculation:**
  $$S_{\text{raw}} = 45 \times \text{MandatorySkillCoverage} + 20 \times \text{OptionalSkillCoverage} + 20 \times \text{ExpRatio} + 10 \times \text{EduMatch} + 5 \times \text{DomainCoherence}$$
  Subject to hard gating penalties: missing any mandatory skill applies a 25-point penalty.
- **Suitability Class Assignment:**
  - `Suitable`: $S \ge 80$ AND $\text{MissingMandatory} == 0$ AND $\text{ExpGap} \le 1.0$
  - `Partially Suitable`: $50 \le S < 80$ OR ($\text{MissingMandatory} \le 1$ with $\text{ExpRatio} \ge 0.7$)
  - `Unsuitable`: $S < 50$ OR ($\text{MissingMandatory} \ge 2$) OR ($\text{ExpGap} \ge 3.0$)

### 10.3 Potential Biases & Mitigations

| Identified Bias | Source & Description | Algorithmic Mitigation Applied |
| :--- | :--- | :--- |
| **Keyword Stuffing Bias** | Candidates artificially repeating skills in resumes to game lexical matching algorithms. | Skills are counted once each, and the score also depends on experience and education, which repeating keywords can't change. NOTE: TF-IDF and keyword overlap can still be inflated this way. |
| **Institutional / College Tier Bias** | Models over-indexing on elite university names, causing unfair rejection of qualified non-traditional applicants. | Explicitly excluded university names and institutional rankings from all feature vectors. Education is evaluated strictly on degree attainment level (Bachelor's, Master's, etc.). |
| **Gender & Demographic Proxies** | Stylistic text differences or name tokens correlating with gender, ethnicity, or nationality. | Stripped all candidate names, gender pronouns, contact information, and demographic indicators during text preprocessing. |
| **Formatting & Layout Bias** | Multi-column PDF parsing truncating text or altering word order. | Normalized text extraction with layout-agnostic tokenizers and section-independent bag-of-words representations. |

---

## 11. Model Comparison Summary

Results from one run of `python train.py` (2,500 rows, 70/15/15 split, `random_state=42`). The four models are compared on the validation set. 3-class accuracy uses the app's cut-offs (>= 60 Suitable, >= 30 Partially Suitable).

| Model | Validation MAE | Validation RMSE | Validation R² | 3-class accuracy (test) |
| :--- | :---: | :---: | :---: | :---: |
| Ridge (baseline) | 7.45 | 9.57 | 0.906 | 0.843 |
| **Random Forest** | **5.53** | **7.23** | **0.947** | **0.869** |
| Gradient Boosting | 5.67 | 7.41 | 0.944 | 0.856 |
| SVR | 6.09 | 8.03 | 0.934 | 0.848 |

Random Forest has the best validation R², so `train.py` saves it. On the held-out test set it gets **MAE 5.62, RMSE 7.35, R² 0.946**. 5-fold CV on the train + validation rows gives MAE 5.66 ± 0.22.

These numbers come from synthetic data made by `data/generate_dataset.py`, whose scores are a weighted formula plus noise. Expect worse results on real resumes.

---

## 12. Dependencies & System Requirements

- **Operating System:** Windows 10/11, macOS 12+, or Ubuntu 20.04+ Linux
- **Python Runtime:** Python 3.10.x or 3.11.x
- **Key Python Packages:**
  - `numpy>=1.24.0` (Array operations and matrix math)
  - `pandas>=2.0.0` (Tabular data manipulation and schema enforcement)
  - `scikit-learn>=1.3.0` (Ridge, RandomForest, GradientBoosting, SVR, TF-IDF)
  - `nltk>=3.8.0` (Natural language processing and stopword removal)
  - `matplotlib>=3.7.0` & `seaborn>=0.12.0` (Evaluation plots and statistical visualization)
  - `streamlit>=1.28.0` (Interactive web user interface)
  - `PyPDF2>=3.0.0` (Document text extraction from PDF resumes)
  - `joblib>=1.3.0` (Model serialization and pipeline persistence)

---

## 13. AI Tools Disclosure

In accordance with CampusPe technical assessment guidelines regarding transparency and independent validation:
- **AI Tool Usage:** Google Gemini was utilized as an AI programming assistant for scaffolding boilerplate code, optimizing regex string patterns, and structuring Markdown documentation templates.
- **Human Review & Independent Validation:** All machine learning architectures, feature engineering logic, statistical formulations, experimental evaluations, and critical thinking analyses were independently designed, authored, reviewed, debugged, and validated by the candidate. No paid external LLM APIs (e.g., OpenAI, Anthropic) are called at runtime during model training or inference.

---

## 14. Assumptions & Known Limitations

1. **Synthetic Data Domain Gap:** Training was conducted on structured synthetic distributions. While controlled and balanced, synthetic profiles exhibit higher structural consistency than idiosyncratic real-world CVs. See `analysis/critical_thinking.md` (Question 6) for our semi-supervised domain adaptation mitigation plan.
2. **Syntactic Skill Matching:** The feature pipeline extracts skills with regex and an alias table. It does not parse deep contextual nuances (e.g., distinguishing between a candidate who *led* a Kubernetes migration vs. one who merely *assisted*).
3. **Static Skill Taxonomy:** The built-in skill dictionary covers over 150 standard technical skills. Emerging tools (e.g., newly released open-source libraries) require periodic dictionary expansion or dense vector embedding fallbacks.
4. **Language Restriction:** The current preprocessing pipeline is optimized for English-language resumes and job descriptions.

---

## 15. License & Author Details

- **Author:** AI/ML Engineering Candidate
- **Assessment:** CampusPe Technical Assignment
- **Submission Date:** November 29, 2026
- **Contact:** `contactus@campuspe.com` | CampusPe Technical Hiring Team
