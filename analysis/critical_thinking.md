# Critical Thinking Notes

**Project:** Resume-Job Suitability Matcher (CampusPe AI/ML assessment)

**How to read this:** each answer has a short *Plain English* line first, then the technical detail.

---

## Q1. How do you check that a model with 98% accuracy is reliable?

**Plain English:** A very high score is a warning sign, not a prize. First find out if the model is really smart or just got lucky or cheated.

- **Class imbalance (accuracy paradox).** If 98% of candidates are "unsuitable", a dummy model that always says "unsuitable" is also 98% accurate. Compare against a DummyClassifier baseline.
- **Better metrics.** Use balanced accuracy, macro F1, MCC and PR-AUC. They do not hide mistakes on the rare "suitable" class.
- **Data leakage.** Check that the label is not hiding inside the features, and that TF-IDF and scalers are fitted on training data only (use a scikit-learn Pipeline). If one person or job appears in both train and test, split by group (GroupKFold).
- **Cross-validation.** Run repeated stratified k-fold. If the score swings a lot between folds, the result is not stable.
- **Out-of-domain test.** Test on job types the model never saw. A leaky model collapses here.
- **Calibration.** Check that "90% sure" really means right about 90% of the time (reliability diagram, Brier score).
- **Stress tests.** Paste keywords into an unrelated resume, send blank input, pair a senior with an internship. The score should react sensibly.

---

## Q2. How do you find the root cause of wrong predictions?

**Plain English:** Do not just count the errors. Sort them into groups, find out why the model got each one wrong, then check whether the text was even read correctly.

1. **Bucket the errors.** Split them into false positives, false negatives and "off by one band". Tag each with a cause: skill mismatch, experience gap, education, wrong domain, or bad parsing.
2. **Feature attribution.** Use SHAP (or feature importance) to see which feature pushed the score the wrong way. Example: a high TF-IDF similarity can outweigh a big experience gap.
3. **Residual analysis.** Plot error against predicted score and against experience level. Look for patterns, such as under-predicting the top scores (regression to the mean).
4. **Counterfactual test.** Change one thing (2 years to 4 years, "Postgres" to "PostgreSQL") and see if the answer flips. If it does, you found the cause.
5. **Parser audit.** Read the raw extracted text. Look for merged words, lost table columns, or negation like "no AWS experience" being counted as a skill.

---

## Q3. How do you improve the model without new data?

**Plain English:** Get more out of the data you already have: better inputs, smarter rules, and a stronger combination of models.

- **Better features.** Split skills into mandatory and optional coverage, and add an experience ratio and deficit. Map degrees to an ordered scale (diploma < bachelor < master < PhD).
- **Skill knowledge.** Add an alias table (k8s = kubernetes, postgres = postgresql) and simple implications (PyTorch implies deep learning).
- **Character n-grams.** Add 3-5 character TF-IDF so typos and compound words still match.
- **Augmentation.** Shuffle resume sections, swap synonyms, randomly drop a skill. This teaches the model not to depend on layout or exact wording.
- **Ensembling.** Stack Random Forest, gradient boosting and Ridge, with out-of-fold predictions feeding a meta-learner.
- **Tuning.** Use Bayesian search (Optuna) instead of a blind grid search.

---

## Q4. How does it handle unseen skills, roles and profiles?

**Plain English:** New tools appear every month. The system should still make a sensible guess and say when it is unsure, instead of failing quietly.

Use a **fallback ladder**, from most to least certain:

1. **Dictionary and alias match.** Highest confidence.
2. **Fuzzy matching** (Levenshtein distance, thresholds around 80-90%) for typos and spelling variants. It must never turn "Java" into "JavaScript".
3. **Character n-grams** so "TensorFlow-Lite" still looks close to "TensorFlow".
4. **Sentence embeddings** (for example all-MiniLM-L6-v2) so "orchestration tooling" can still relate to "Kubernetes".
5. **Structural fallback.** Use experience and education only, and mark the result as low confidence.

Also output an **uncertainty score** (share of unknown tokens). If it is high, tell the recruiter to review manually. Log unknown terms, cluster them, and add the real ones to the skill list.

---

## Q5. How do you monitor the model after deployment?

**Plain English:** A model rarely crashes. It slowly gets worse without anyone noticing. So we watch the inputs, the outputs and what recruiters actually do.

- **Data drift.** Compare live inputs with training data using the KS test and PSI. PSI below 0.1 is healthy, 0.1-0.25 is a warning, above 0.25 is an alert.
- **Output monitoring.** Track the daily share of each class and the score histogram. A sudden jump (12% suitable to 45%) usually means a parsing bug.
- **Delayed feedback.** Real outcomes (interview, offer, retention) take months, so use proxies such as the **recruiter override rate**.
- **Safe releases.** Run the new model in shadow mode first, then a 90/10 A/B test before full rollout.
- **Fairness.** Apply the four-fifths rule to selection rates across groups. Below 0.80, raise an alert and pause automated filtering.

---

## Q6. What are the three biggest limitations, and how would you fix them?

**Plain English:** The model learned from fake, tidy data and reads keywords, not meaning. Both are fixable.

### 1. Synthetic training data
The 2,500 rows are generated from templates, so they are cleaner than real resumes. Scores on this data (R² about 0.95) are probably higher than real-world scores.
**Fix:** Add noise (missing headers, PDF extraction errors, casual wording), and keep a small hand-labelled "golden" set of about 100 real resumes for honest testing.

### 2. Keyword matching, not meaning
Skills come from regex and an alias table plus TF-IDF. So "built a Kubernetes platform" and "did a Kubernetes tutorial" look the same, and a negative mention ("decided against Docker") can still count as a skill. Generic phrases such as "communication" are also picked up as skills.
**Fix:** Add a cross-encoder or sentence embeddings that understand context and negation, and weight skills by where they appear (project bullets count more than a skills list).

### 3. Fixed skill list
The skill list and alias table are written by hand. New tools (vLLM, Polars, DuckDB) are missed until someone adds them, and each new industry needs more manual work.
**Fix:** Use an NER model to find skills from context, and sync with public taxonomies such as ESCO and O*NET.
