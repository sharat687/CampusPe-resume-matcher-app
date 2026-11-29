# Critical Thinking Notes

**Project:** Resume-Job Suitability Matcher (CampusPe AI/ML assessment)

---

## Q1. How do you check that a model with 98% accuracy is reliable?

A very high score is a warning sign, not a prize. Before trusting it, rule out imbalance, leakage, lucky splits and poor calibration.

```mermaid
flowchart TD
    A["Model reports 98% accuracy"] --> B{"Beats a dummy baseline?"}
    B -- No --> X["Class imbalance: model learned nothing"]
    B -- Yes --> C{"Any data leakage?"}
    C -- Yes --> Y["Fix the split and the pipeline, then retrain"]
    C -- No --> D{"Stable across CV folds?"}
    D -- No --> Z["Lucky split, high variance"]
    D -- Yes --> E{"Calibrated and passes stress tests?"}
    E -- No --> W["Overconfident or easy to game"]
    E -- Yes --> OK["Score can be trusted"]
```

### 1.1 Class imbalance (accuracy paradox)
If 98% of candidates are "unsuitable", a dummy model that always predicts "unsuitable" is also 98% accurate:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{0 + 980}{0 + 980 + 0 + 20} = 0.98$$

Here $TP = 0$, so the model finds no good candidates at all. Always compare against `DummyClassifier(strategy="most_frequent")`.

### 1.2 Better metrics
- **Balanced accuracy:** $\frac{1}{2}\left(\frac{TP}{TP+FN} + \frac{TN}{TN+FP}\right)$
- **F1 score:** $F_1 = \frac{2 \cdot P \cdot R}{P + R}$, averaged per class (macro F1) so the rare class counts equally.
- **MCC:** $\frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$, which stays near 0 for a dummy model.
- **PR-AUC:** more honest than ROC-AUC when positives are rare.

For this project (a regression score from 0 to 100), also report MAE, RMSE and $R^2$:

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|, \qquad R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

### 1.3 Data leakage
- **Target leakage:** the label, or the rule used to make it, hides inside a feature.
- **Preprocessing leakage:** TF-IDF or scalers fitted on the full data before the split. Fit them on training data only, using a scikit-learn `Pipeline`.
- **Duplicate leakage:** the same candidate or job template appears in train and test. Split by group with `GroupKFold`.

### 1.4 Stable validation
- Run repeated stratified k-fold (for example 5 folds, 5 repeats). A large spread between folds means the score is not stable.
- Test on an **out-of-domain** set (job types never seen in training). A leaky model collapses here.

### 1.5 Calibration
A predicted "90% suitable" should be right about 90% of the time. Check with a reliability diagram and the Brier score:

$$\text{BS} = \frac{1}{N}\sum_{i=1}^{N}(f_i - y_i)^2$$

### 1.6 Stress tests
- **Keyword stuffing:** paste "Python, Kubernetes, AWS" into an unrelated resume. The score should not jump.
- **Empty input:** blank or one-word input should get a low score, not a crash.
- **Seniority flip:** a senior engineer against an internship, and a student against a senior role.
- **Section order:** moving the education section to the top should barely change the score.

---

## Q2. How do you find the root cause of wrong predictions?

```mermaid
flowchart LR
    A["Wrong predictions"] --> B["1. Bucket errors<br/>FP / FN / off by one"]
    B --> C["2. SHAP attribution<br/>which feature pushed it"]
    C --> D["3. Residual analysis<br/>bias by score and group"]
    D --> E["4. Counterfactual test<br/>change one input"]
    E --> F["5. Parser audit<br/>read the raw text"]
    F --> G["Root cause found"]
```

### 2.1 Bucket the errors
Split errors into false positives, false negatives, and "off by one band" cases. Tag each with a likely cause:
- skill mismatch
- experience gap
- education or certification
- wrong domain (right skill, unrelated context)
- bad parsing

### 2.2 Feature attribution (SHAP)
SHAP splits one prediction into the contribution of each feature:

$$f(x) = \phi_0 + \sum_{i=1}^{M}\phi_i(x)$$

where $\phi_0$ is the average prediction and $\phi_i$ is the push from feature $i$. If `tfidf_similarity` has a large positive $\phi$ that outweighs a big experience gap, the model is acting like a keyword counter.

### 2.3 Residual analysis
Look at residuals $e_i = y_i - \hat{y}_i$:
- Plot $e_i$ against $\hat{y}_i$ to find bias at the extremes (for example, under-predicting scores above 80).
- Group residuals by experience band (0-2, 3-5, 6-10, 10+ years) to see whether one group is scored unfairly.

### 2.4 Counterfactual test
Change one input and see whether the result flips:
- 2 years to 4 years flips the label, so the experience threshold is the cause.
- "Postgres" to "PostgreSQL" flips the label, so the alias table is the cause.

### 2.5 Parser audit
Read the raw extracted text. Look for merged words, lost table columns, and negation such as "no AWS experience" being counted as a skill.

---

## Q3. How do you improve the model without new data?

```mermaid
flowchart TD
    A["Existing 2,500 rows"] --> B["Better features<br/>coverage, exp ratio, degree scale"]
    A --> C["Skill knowledge<br/>aliases, implications"]
    A --> D["Augmentation<br/>shuffle, synonyms, dropout"]
    B --> E["Base models<br/>RF, GBM, Ridge"]
    C --> E
    D --> E
    E --> F["Out-of-fold predictions"]
    F --> G["Meta-model (stacking)"]
    G --> H["Tuned with Optuna"]
```

### 3.1 Better features
Directional skill coverage instead of symmetric Jaccard:

$$\text{Coverage}_{\text{mandatory}} = \frac{|S_{\text{cand}} \cap S_{\text{mand}}|}{|S_{\text{mand}}|}$$

Experience features:

$$\text{ExpRatio} = \min\left(2,\ \frac{Y_{\text{cand}}}{\max(1, Y_{\text{req}})}\right), \qquad \text{ExpDeficit} = \max(0,\ Y_{\text{req}} - Y_{\text{cand}})$$

Education as an ordered scale: none = 0, diploma = 1, bachelor = 2, master = 3, PhD = 4.

### 3.2 Skill knowledge
- **Aliases:** `k8s → kubernetes`, `postgres → postgresql`, `golang → go`.
- **Implications:** PyTorch implies deep learning and Python.

### 3.3 Character n-grams
Add TF-IDF on character n-grams ($n = 3$ to $5$), so typos and compound words still match. TF-IDF weight:

$$\text{tfidf}(t, d) = \text{tf}(t, d) \cdot \log\frac{N}{1 + \text{df}(t)}$$

### 3.4 Data augmentation
- Shuffle resume sections.
- Swap synonyms with probability $p = 0.2$.
- Drop a random skill with probability $p = 0.05$.

### 3.5 Ensembling
Stack several models (Random Forest, gradient boosting, Ridge). Train them with 5-fold out-of-fold predictions, then fit a meta-model on top:

$$\hat{y} = \sum_{k=1}^{K}\beta_k \hat{y}_k, \qquad \beta_k \ge 0,\ \sum_k \beta_k = 1$$

### 3.6 Hyperparameter tuning
Use Bayesian search (Optuna) over `max_depth`, `min_samples_leaf`, `learning_rate` and regularisation, optimising cross-validated MAE.

---

## Q4. How does it handle unseen skills, roles and profiles?

New tools appear every month, so the system needs a fallback ladder, from most to least certain:

```mermaid
flowchart TD
    A["Unseen term in resume or JD"] --> B{"In dictionary or alias table?"}
    B -- Yes --> H["Match, high confidence"]
    B -- No --> C{"Fuzzy similarity >= 0.90?"}
    C -- Yes --> M["Match, moderate confidence"]
    C -- No --> D{"Char n-gram or embedding close?"}
    D -- Yes --> I["Match, inferred confidence"]
    D -- No --> E["Fallback: experience + education only"]
    E --> R["Flag for recruiter review"]
    I --> L["Log term for skill list update"]
    E --> L
```

1. **Dictionary and alias match.** Highest confidence.
2. **Fuzzy match.** Levenshtein-based similarity:

   $$\text{Sim}(s_1, s_2) = 1 - \frac{\text{Lev}(s_1, s_2)}{\max(|s_1|, |s_2|)}$$

   Accept at 0.90 or above, flag between 0.80 and 0.89, reject below 0.80. It must never merge "Java" and "JavaScript".
3. **Character n-grams.** "TensorFlow-Lite" still shares most n-grams with "TensorFlow".
4. **Sentence embeddings** (for example `all-MiniLM-L6-v2`), compared with cosine similarity:

   $$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|}$$

5. **Structural fallback.** Use only experience and education, and mark the result as low confidence.

### Uncertainty score

$$U = 1 - \frac{\text{known tokens}}{\text{total tokens}}$$

If $U > 0.4$, tell the recruiter to review manually. Log unknown terms, cluster them, and add the real ones to the skill list.

---

## Q5. How do you monitor the model after deployment?

A model rarely crashes. It slowly gets worse without anyone noticing, so watch the inputs, the outputs and recruiter behaviour.

```mermaid
flowchart LR
    A["Live resumes and JDs"] --> B["Model"]
    B --> C["Scores and labels"]
    A -.-> D["Input drift<br/>KS test, PSI"]
    C -.-> E["Output drift<br/>class share, histogram"]
    C --> F["Recruiter decisions"]
    F -.-> G["Override rate"]
    C -.-> H["Fairness<br/>four-fifths rule"]
    D --> K{"Alert?"}
    E --> K
    G --> K
    H --> K
    K -- Yes --> L["Investigate, retrain or roll back"]
```

### 5.1 Data drift
- **KS test** for numeric features (experience, similarity scores):

  $$D = \sup_x |F_{\text{train}}(x) - F_{\text{live}}(x)|$$

  Alert when $p < 0.01$.
- **Population Stability Index (PSI):**

  $$\text{PSI} = \sum_{k=1}^{K}(A_k - R_k)\ln\frac{A_k}{R_k}$$

  | PSI | Meaning |
  |-----|---------|
  | < 0.1 | Healthy |
  | 0.1 - 0.25 | Warning |
  | ≥ 0.25 | Serious drift, investigate |

### 5.2 Output monitoring
Track the daily share of each label and the score histogram (mean, median, standard deviation). A sudden jump, such as "suitable" going from 12% to 45%, usually means a parsing bug.

### 5.3 Delayed feedback
Real outcomes (interview, offer, 90-day retention) take months. Use a proxy in the meantime:

$$\text{Override rate} = \frac{\text{shortlisted by recruiter but predicted unsuitable}}{\text{total shortlisted}}$$

An override rate above 15% means the model no longer matches how recruiters judge candidates.

### 5.4 Safe releases
Run a new model in shadow mode first (logged, not shown), then a 90/10 A/B test before full rollout.

### 5.5 Fairness
Apply the four-fifths rule:

$$\frac{\text{selection rate of group}}{\text{selection rate of best group}} \ge 0.8$$

Below 0.8, raise an alert and pause automated filtering.

---

## Q6. What are the three biggest limitations, and how would you fix them?

```mermaid
flowchart LR
    L1["Synthetic data"] --> F1["Add noise + golden test set"]
    L2["Keyword matching"] --> F2["Cross-encoder + skill weighting"]
    L3["Fixed skill list"] --> F3["NER + ESCO / O*NET sync"]
```

### 1. Synthetic training data
The 2,500 rows come from templates, so they are cleaner than real resumes. Test results (MAE about 5.6, $R^2$ about 0.95) are probably higher than real-world performance, because the model learns the generator's own rules.

**Fix:**
- Add noise: drop 10-25% of section headers, add PDF extraction errors, use casual wording.
- Keep a hand-labelled "golden" set of about 100 real resumes for honest testing.

### 2. Keyword matching, not meaning
Skills come from regex rules, an alias table and TF-IDF. So:
- "built a Kubernetes platform" and "did a Kubernetes tutorial" look the same;
- "decided against Docker" still counts Docker as a skill;
- generic phrases like "communication skills" are picked up as skills.

**Fix:**
- Add a cross-encoder or sentence embeddings that understand context and negation.
- Weight skills by where they appear:

  $$W_{\text{skill}} = 1.0 \cdot \mathbb{I}(\text{project}) + 0.5 \cdot \mathbb{I}(\text{skills list}) + 0.2 \cdot \mathbb{I}(\text{education})$$

### 3. Fixed skill list
The skill list and alias table are written by hand. New tools (vLLM, Polars, DuckDB) are missed until someone adds them, and each new industry needs more manual work.

**Fix:**
- Use an NER model to find skills from sentence context.
- Sync with public taxonomies such as ESCO and O*NET.
- Place a new skill near related ones by averaging the embeddings of skills it often appears with.
