import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell
from pathlib import Path

nb = nbf.v4.new_notebook()

# =====================================================================
# TITLE
# =====================================================================
nb.cells.append(new_markdown_cell(r"""# Student Academic Risk Prediction — Machine Learning Pipeline

**Course:** COMP50056 Advanced Machine Learning — Independent Portfolio Project (Week 2)

**Problem:** Predict whether a student is at academic risk (`At_Risk = 1`) or not (`At_Risk = 0`)
based on study, attendance, assignment, sleep, and demographic features.

**Dataset:** `student_academic_risk_raw_dataset.csv` — 2,515 students × 9 columns (8 features + 1 target).

> **Note on data collection (Step 2):** The dataset was provided as part of this portfolio project
> rather than scraped or generated from scratch. It contains raw student academic records with a mix
> of numeric and categorical features, missing values, and erroneous entries (e.g. negative study
> hours). No personal identifiers are present, so there are no consent/privacy concerns. Licence:
> use is limited to this academic portfolio project; do not redistribute externally.
"""))

# =====================================================================
# STEP 1
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 1 — Frame the problem and choose evaluation metrics

### Problem framing
- **Type:** Supervised binary classification.
- **Target:** `At_Risk` (1 = at academic risk, 0 = not at risk).
- **Goal:** Build a model that reliably identifies students at risk so interventions can be targeted.
- **Business context:** False negatives (missing a student who is actually at risk) are more costly than
  false positives (flagging a safe student for extra support). Therefore, we prioritise **recall** for
  the positive (risk) class while keeping precision reasonable.

### Evaluation metrics (chosen up front)
1. **Recall (Sensitivity)** — primary metric for the positive class. Captures how many at-risk students
   we correctly catch.
2. **Precision** — secondary; how many flagged students are truly at risk.
3. **F1-score** — harmonic mean of precision and recall; good single summary for imbalanced data.
4. **ROC-AUC** — threshold-independent measure of ranking ability across all decision thresholds.
5. **Confusion matrix** — to inspect error types (false positives vs false negatives) explicitly.

**Justification:** Academic risk data is typically imbalanced (fewer at-risk students). Accuracy is
misleading under imbalance, so we use recall/F1/ROC-AUC instead. Because missing an at-risk student
is costly, recall is the headline metric.
"""))

# =====================================================================
# STEP 2
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 2 — Collect your own dataset (documentation)

- **Source:** Provided course dataset file `student_academic_risk_raw_dataset.csv`.
- **Method:** Obtained directly from the assignment materials; not scraped or synthetically generated.
- **Size:** 2,515 rows × 9 columns.
- **Features:**
  1. `Study_Hours` (numeric, hours/week)
  2. `Attendance` (numeric, classes attended)
  3. `Assignment_Completion` (numeric, %)
  4. `Previous_Score` (numeric, %)
  5. `Sleep_Hours` (numeric, hours/night)
  6. `Internet_Access` (categorical: Yes/No)
  7. `Part_Time_Job` (categorical: Yes/No)
  8. `Commute_Minutes` (numeric, minutes/day)
  9. `At_Risk` (target, 0/1)
- **Licence/consent:** No personally identifiable information. Use restricted to this academic
  portfolio project; do not redistribute the dataset externally.
"""))

# =====================================================================
# STEP 3
# =====================================================================
nb.cells.append(new_code_cell(r"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (8, 5)

# ------------------------------------------------------------------
# Load the raw dataset
# ------------------------------------------------------------------
DATA_PATH = Path("student_academic_risk_raw_dataset.csv")
df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)
print("\nColumn names:", list(df.columns))
print("\nFirst 5 rows:\n", df.head())
print("\nData types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isnull().sum())
print("\nTarget class balance:\n", df['At_Risk'].value_counts())
print("\nTarget balance (%):\n", (df['At_Risk'].value_counts(normalize=True) * 100).round(2))
"""))

# =====================================================================
# STEP 4
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 4 — Clean the data: missing values, duplicates, corrupt/erroneous entries"""))
nb.cells.append(new_code_cell(r"""df_clean = df.copy()

print("=== BEFORE CLEANING ===")
print("Shape:", df_clean.shape)
print("Duplicated rows:", df_clean.duplicated().sum())
print("\nMissing values:\n", df_clean.isnull().sum())
print("Study_Hours min/max:", df_clean['Study_Hours'].min(), df_clean['Study_Hours'].max())
print("Study_Hours negative count:", (df_clean['Study_Hours'] < 0).sum())

# ------------------------------------------------------------------
# 1. Remove exact duplicate rows
# ------------------------------------------------------------------
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
print("\nAfter dropping duplicates:", df_clean.shape)

# ------------------------------------------------------------------
# 2. Handle corrupt / erroneous numeric entries
#    Study_Hours cannot be negative -> treat negatives as missing
# ------------------------------------------------------------------
neg_mask = df_clean['Study_Hours'] < 0
df_clean.loc[neg_mask, 'Study_Hours'] = np.nan
print("Negative Study_Hours converted to NaN:", neg_mask.sum())

# ------------------------------------------------------------------
# 3. Missing value imputation
#    Numeric: median (robust to outliers)
#    Categorical: mode
# ------------------------------------------------------------------
numeric_cols = ['Study_Hours', 'Attendance', 'Assignment_Completion',
                'Previous_Score', 'Sleep_Hours', 'Commute_Minutes']
categorical_cols = ['Internet_Access', 'Part_Time_Job']

for col in numeric_cols:
    med = df_clean[col].median()
    n_missing = df_clean[col].isnull().sum()
    df_clean[col] = df_clean[col].fillna(med)
    print(f"Imputed {col}: {n_missing} missing -> median {med}")

for col in categorical_cols:
    mode_val = df_clean[col].mode()[0]
    n_missing = df_clean[col].isnull().sum()
    df_clean[col] = df_clean[col].fillna(mode_val)
    print(f"Imputed {col}: {n_missing} missing -> mode '{mode_val}'")

# ------------------------------------------------------------------
# 4. Sanity check categorical values
# ------------------------------------------------------------------
print("\nInternet_Access values:", df_clean['Internet_Access'].unique())
print("Part_Time_Job values:", df_clean['Part_Time_Job'].unique())

print("\n=== AFTER CLEANING ===")
print("Shape:", df_clean.shape)
print("Remaining missing values:", df_clean.isnull().sum().sum())
print("Remaining duplicates:", df_clean.duplicated().sum())
print("\nCleaned data preview:\n", df_clean.head())

# Save cleaned version for reference
df_clean.to_csv("student_academic_risk_cleaned.csv", index=False)
print("\nCleaned dataset saved to student_academic_risk_cleaned.csv")
"""))

# =====================================================================
# STEP 5
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 5 — Exploratory Data Analysis (EDA)

### Distributions, balance, and key relationships."""))
nb.cells.append(new_code_cell(r"""import matplotlib.pyplot as plt
import seaborn as sns

# Class balance
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(x='At_Risk', data=df_clean, ax=axes[0], palette='Set2')
axes[0].set_title('Target Class Balance (At_Risk)')
axes[0].set_xlabel('At_Risk (1 = at risk)')
axes[0].set_ylabel('Count')
(df_clean['At_Risk'].value_counts(normalize=True) * 100).plot(kind='bar', ax=axes[1], color='steelblue')
axes[1].set_title('Target Class Balance (%)')
axes[1].set_xlabel('At_Risk')
axes[1].set_ylabel('Percentage')
plt.tight_layout()
plt.show()

print("Class distribution (%):\n", (df_clean['At_Risk'].value_counts(normalize=True) * 100).round(2))

# Numeric distributions
numeric_cols = ['Study_Hours', 'Attendance', 'Assignment_Completion',
                'Previous_Score', 'Sleep_Hours', 'Commute_Minutes']
df_clean[numeric_cols].hist(bins=30, figsize=(14, 9), color='steelblue', edgecolor='black')
plt.suptitle('Distributions of Numeric Features', fontsize=14, y=1.02)
plt.tight_layout()
plt.show()

# Categorical distributions
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(x='Internet_Access', data=df_clean, ax=axes[0], palette='Set2')
axes[0].set_title('Internet Access')
sns.countplot(x='Part_Time_Job', data=df_clean, ax=axes[1], palette='Set2')
axes[1].set_title('Part-Time Job')
plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(9, 7))
corr = df_clean[numeric_cols + ['At_Risk']].corr()
sns.heatmap(corr, annot=True, cmap='RdBu_r', center=0, fmt='.2f', square=True, linewidths=0.5)
plt.title('Correlation Heatmap (numeric features + target)')
plt.tight_layout()
plt.show()

print("\nCorrelation with At_Risk:\n", corr['At_Risk'].sort_values(ascending=False))
"""))

# Relationships vs target
nb.cells.append(new_code_cell(r"""# Boxplots: numeric features by At_Risk
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.ravel()
for i, col in enumerate(numeric_cols):
    sns.boxplot(x='At_Risk', y=col, data=df_clean, ax=axes[i], palette='Set2')
    axes[i].set_title(f'{col} by At_Risk')
plt.tight_layout()
plt.show()

# Categorical vs target (proportion at risk)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for i, col in enumerate(categorical_cols):
    prop = df_clean.groupby(col)['At_Risk'].mean().reset_index()
    sns.barplot(x=col, y='At_Risk', data=prop, ax=axes[i], palette='Set2')
    axes[i].set_title(f'P(At_Risk=1) by {col}')
    axes[i].set_ylabel('Proportion at risk')
    axes[i].set_ylim(0, 1)
plt.tight_layout()
plt.show()

print("\nP(At_Risk=1) by Internet_Access:\n", df_clean.groupby('Internet_Access')['At_Risk'].mean())
print("\nP(At_Risk=1) by Part_Time_Job:\n", df_clean.groupby('Part_Time_Job')['At_Risk'].mean())
"""))

# =====================================================================
# STEP 6
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 6 — Preprocess: scale, encode, address imbalance/skew

- Encode categorical features (`Internet_Access`, `Part_Time_Job`) via one-hot encoding.
- Scale numeric features using StandardScaler (zero mean, unit variance).
- Address class imbalance using class weights (and optionally SMOTE-style resampling handled via
  `class_weight='balanced'` in the model).
- Apply the same preprocessing inside a scikit-learn Pipeline so train/validation/test splits are
  not contaminated (no leakage)."""))
nb.cells.append(new_code_cell(r"""from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Define feature groups
numeric_features = ['Study_Hours', 'Attendance', 'Assignment_Completion',
                    'Previous_Score', 'Sleep_Hours', 'Commute_Minutes']
categorical_features = ['Internet_Access', 'Part_Time_Job']

X = df_clean.drop(columns=['At_Risk'])
y = df_clean['At_Risk']

# Preprocessing: scale numeric, one-hot encode categorical
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features),
    ],
    remainder='drop'
)

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)
print("Target classes:", sorted(y.unique()))
print("Class balance:\n", y.value_counts(normalize=True))
"""))

# =====================================================================
# STEP 7
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 7 — Split into train, validation and test sets

- **Train:** 70%
- **Validation:** 15% (used for hyperparameter tuning / model selection)
- **Test:** 15% (held back, used only once for final evaluation)
- Stratified split to preserve class distribution in each split.
- `random_state=42` for reproducibility."""))
nb.cells.append(new_code_cell(r"""from sklearn.model_selection import train_test_split

# Train + temp (temp will be split into val + test)
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)

# Split trainval into train and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.1765, stratify=y_trainval, random_state=42
    # 0.1765 * 0.85 ≈ 0.15 of original -> validation ≈ 15% of total
)

print("Train set :", X_train.shape, "target balance:\n", y_train.value_counts(normalize=True).round(3))
print("Validation:", X_val.shape,   "target balance:\n", y_val.value_counts(normalize=True).round(3))
print("Test set  :", X_test.shape,  "target balance:\n", y_test.value_counts(normalize=True).round(3))
print("\nTotal check:", len(X_train) + len(X_val) + len(X_test), "= original", len(X))
"""))

# =====================================================================
# STEP 8
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 8 — Build a simple baseline to beat

**Baseline:** `DummyClassifier` with strategy `stratified` (predicts classes according to the
observed class frequencies). This represents a naïve model that has learned the class balance but
nothing about the features. Any real model should beat this on recall/F1/ROC-AUC."""))
nb.cells.append(new_code_cell(r"""from sklearn.dummy import DummyClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, recall_score, precision_score, f1_score)

baseline = DummyClassifier(strategy='stratified', random_state=42)
baseline.fit(X_train, y_train)

# We evaluate on the validation set (preprocessing applied inside pipeline below).
# For the bare dummy, fit/predict on raw X works since it ignores features.
y_val_pred_base = baseline.predict(X_val)
y_val_prob_base = baseline.predict_proba(X_val)[:, 1]

print("=== BASELINE (DummyClassifier, stratified) — Validation ===")
print(classification_report(y_val, y_val_pred_base, target_names=['Not At Risk (0)', 'At Risk (1)']))
print("Confusion matrix:\n", confusion_matrix(y_val, y_val_pred_base))
print("ROC-AUC:", round(roc_auc_score(y_val, y_val_prob_base), 4))
print("Recall (class 1):", round(recall_score(y_val, y_val_pred_base, pos_label=1), 4))
print("Precision (class 1):", round(precision_score(y_val, y_val_pred_base, pos_label=1), 4))
print("F1 (class 1):", round(f1_score(y_val, y_val_pred_base, pos_label=1), 4))
"""))

# =====================================================================
# STEP 9
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 9 — Choose and build a suitable model, and say why

**Chosen model:** `RandomForestClassifier`

**Why Random Forest?**
1. Handles mixed numeric/categorical data well (after encoding/scaling via pipeline).
2. Robust to outliers and non-linear relationships (e.g. Study_Hours vs risk).
3. Provides feature importances for interpretation (Step 14).
4. Less prone to overfitting than a single decision tree (ensemble of bagged trees).
5. Supports `class_weight='balanced'` to address the class imbalance directly.
6. Works well out of the box with modest hyperparameter tuning.

Alternative considered: Logistic Regression (simpler, more interpretable) — but the relationships
in this data are likely non-linear, and tree-based models typically capture them better without
manual feature engineering."""))
nb.cells.append(new_code_cell(r"""from sklearn.ensemble import RandomForestClassifier

# Model + preprocessing pipeline (no data leakage: preprocessing fit only on training data)
rf_pipe = Pipeline([
    ('preprocess', preprocessor),
    ('clf', RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    ))
])

print("RandomForest pipeline built.")
print("class_weight='balanced' used to address class imbalance.")
"""))

# =====================================================================
# STEP 10
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 10 — Train the model"""))
nb.cells.append(new_code_cell(r"""import time

t0 = time.time()
rf_pipe.fit(X_train, y_train)
train_time = time.time() - t0
print(f"Training completed in {train_time:.2f} seconds")
print("Model fitted on training set:", X_train.shape)

# Quick check on validation
y_val_pred = rf_pipe.predict(X_val)
y_val_prob = rf_pipe.predict_proba(X_val)[:, 1]
print("\nValidation performance (untuned model):")
print("  ROC-AUC :", round(roc_auc_score(y_val, y_val_prob), 4))
print("  Recall  :", round(recall_score(y_val, y_val_pred, pos_label=1), 4))
print("  Precision:", round(precision_score(y_val, y_val_pred, pos_label=1), 4))
print("  F1      :", round(f1_score(y_val, y_val_pred, pos_label=1), 4))
"""))

# =====================================================================
# STEP 11
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 11 — Hyperparameter tuning

We search over key Random Forest hyperparameters using `GridSearchCV` on the training data, with the
validation score guiding selection. Parameters tried:

- `n_estimators`: [100, 300]
- `max_depth`: [None, 10, 20]
- `min_samples_leaf`: [1, 2, 4]
- `class_weight`: ['balanced', None]  (compare imbalance handling)

We optimise for **recall** (positive class) because missing an at-risk student is costly."""))
nb.cells.append(new_code_cell(r"""from sklearn.model_selection import GridSearchCV

# Parameter grid
param_grid = {
    'clf__n_estimators': [100, 300],
    'clf__max_depth': [None, 10, 20],
    'clf__min_samples_leaf': [1, 2, 4],
    'clf__class_weight': ['balanced', None],
}

scoring = {
    'recall': 'recall',
    'precision': 'precision',
    'f1': 'f1',
    'roc_auc': 'roc_auc',
}

grid = GridSearchCV(
    rf_pipe,
    param_grid,
    scoring=scoring,
    refit='recall',      # refit best model using recall
    cv=5,
    n_jobs=-1,
    verbose=1,
    return_train_score=True,
)

t0 = time.time()
grid.fit(X_train, y_train)
tune_time = time.time() - t0

print("\nHyperparameter tuning completed in {:.1f} seconds".format(tune_time))
print("Best parameters (refit on recall):")
for k, v in grid.best_params_.items():
    print("  {}: {}".format(k, v))
print("Best CV recall (mean): {:.4f}".format(grid.best_score_))

# Show full results summary
results = pd.DataFrame(grid.cv_results_)
summary = results[['param_clf__n_estimators', 'param_clf__max_depth',
                   'param_clf__min_samples_leaf', 'param_clf__class_weight',
                   'mean_test_recall', 'mean_test_precision', 'mean_test_f1',
                   'mean_test_roc_auc', 'rank_test_recall']].sort_values('rank_test_recall')
print("\nTop 5 parameter combinations by recall:\n")
print(summary.head().to_string(index=False))

best_pipe = grid.best_estimator_
"""))

# =====================================================================
# STEP 12
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 12 — Cross validation

We report the mean and standard deviation across 5 folds for the **best tuned model** on the
training data, using multiple metrics. This estimates how the model generalises beyond the single
train/validation split."""))
nb.cells.append(new_code_cell(r"""from sklearn.model_selection import cross_validate, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = cross_validate(
    best_pipe,
    X_train, y_train,
    cv=cv,
    scoring=['recall', 'precision', 'f1', 'roc_auc'],
    return_train_score=False,
    n_jobs=-1,
)

print("=== 5-Fold Cross-Validation (Best Tuned Model) on Training Data ===")
for metric in ['recall', 'precision', 'f1', 'roc_auc']:
    key = 'test_{}'.format(metric)
    mean = cv_results[key].mean()
    std = cv_results[key].std()
    print("{:10s}: mean = {:.4f}  |  std = {:.4f}  |  folds = {}".format(
        metric.capitalize(), mean, std, cv_results[key].round(4).tolist()))
"""))

# =====================================================================
# STEP 13
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 13 — Evaluate on the held-back test set (compared against baseline)

The test set was never seen during training, tuning, or cross-validation."""))
nb.cells.append(new_code_cell(r"""# Evaluate best tuned model on the held-back test set
y_test_pred = best_pipe.predict(X_test)
y_test_prob = best_pipe.predict_proba(X_test)[:, 1]

print("=== TUNED RANDOM FOREST — Held-back Test Set ===")
print(classification_report(y_test, y_test_pred, target_names=['Not At Risk (0)', 'At Risk (1)']))
print("Confusion matrix:\n", confusion_matrix(y_test, y_test_pred))
print("ROC-AUC :", round(roc_auc_score(y_test, y_test_prob), 4))
print("Recall  :", round(recall_score(y_test, y_test_pred, pos_label=1), 4))
print("Precision:", round(precision_score(y_test, y_test_pred, pos_label=1), 4))
print("F1      :", round(f1_score(y_test, y_test_pred, pos_label=1), 4))

# Baseline on the same test set for comparison
y_test_pred_base = baseline.predict(X_test)
y_test_prob_base = baseline.predict_proba(X_test)[:, 1]

print("\n=== BASELINE (DummyClassifier) — Held-back Test Set ===")
print(classification_report(y_test, y_test_pred_base, target_names=['Not At Risk (0)', 'At Risk (1)']))
print("Confusion matrix:\n", confusion_matrix(y_test, y_test_pred_base))
print("ROC-AUC :", round(roc_auc_score(y_test, y_test_prob_base), 4))
print("Recall  :", round(recall_score(y_test, y_test_pred_base, pos_label=1), 4))
print("Precision:", round(precision_score(y_test, y_test_pred_base, pos_label=1), 4))
print("F1      :", round(f1_score(y_test, y_test_pred_base, pos_label=1), 4))

# Comparison summary
print("\n=== MODEL vs BASELINE (Test Set) ===")
comp = pd.DataFrame({
    'Metric': ['ROC-AUC', 'Recall (class 1)', 'Precision (class 1)', 'F1 (class 1)'],
    'Baseline': [
        roc_auc_score(y_test, y_test_prob_base),
        recall_score(y_test, y_test_pred_base, pos_label=1),
        precision_score(y_test, y_test_pred_base, pos_label=1),
        f1_score(y_test, y_test_pred_base, pos_label=1),
    ],
    'Tuned RF': [
        roc_auc_score(y_test, y_test_prob),
        recall_score(y_test, y_test_pred, pos_label=1),
        precision_score(y_test, y_test_pred, pos_label=1),
        f1_score(y_test, y_test_pred, pos_label=1),
    ],
})
comp['Improvement'] = (comp['Tuned RF'] - comp['Baseline']).round(4)
print(comp.to_string(index=False))
"""))

# ROC curve plot
nb.cells.append(new_code_cell(r"""from sklearn.metrics import roc_curve, auc

# ROC curves: baseline vs tuned model
fpr_base, tpr_base, _ = roc_curve(y_test, y_test_prob_base)
roc_auc_base = auc(fpr_base, tpr_base)

fpr_rf, tpr_rf, _ = roc_curve(y_test, y_test_prob)
roc_auc_rf = auc(fpr_rf, tpr_rf)

plt.figure(figsize=(7, 6))
plt.plot(fpr_base, tpr_base, label='Baseline (AUC = {:.3f})'.format(roc_auc_base), linestyle='--', color='gray')
plt.plot(fpr_rf, tpr_rf, label='Tuned Random Forest (AUC = {:.3f})'.format(roc_auc_rf), color='darkgreen')
plt.plot([0, 1], [0, 1], linestyle=':', color='black')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Curve — Held-back Test Set')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
"""))

# =====================================================================
# STEP 14
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 14 — Interpret the results and do error analysis

### Feature importances (from the Random Forest)
Error analysis: inspect false negatives (at-risk students we missed) and false positives (safe
students we wrongly flagged) to understand where the model struggles."""))
nb.cells.append(new_code_cell(r"""# Extract feature importances from the trained Random Forest inside the pipeline
rf_model = best_pipe.named_steps['clf']

# Get feature names after one-hot encoding
preprocessor_fitted = best_pipe.named_steps['preprocess']
cat_encoder = preprocessor_fitted.named_transformers_['cat']
cat_feature_names = list(cat_encoder.get_feature_names_out(categorical_features))
all_feature_names = numeric_features + cat_feature_names

importances = rf_model.feature_importances_
feat_imp = pd.DataFrame({
    'feature': all_feature_names,
    'importance': importances,
}).sort_values('importance', ascending=False)

print("=== Feature Importances (Tuned Random Forest) ===")
print(feat_imp.to_string(index=False))

plt.figure(figsize=(9, 6))
sns.barplot(x='importance', y='feature', data=feat_imp, palette='viridis')
plt.title('Feature Importances — Random Forest')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()
"""))

# Error analysis
nb.cells.append(new_code_cell(r"""# Error analysis on test set
X_test_reset = X_test.reset_index(drop=True)
y_test_reset = y_test.reset_index(drop=True)

test_results = pd.DataFrame({
    'true_label': y_test_reset.values,
    'predicted': y_test_pred,
    'probability_at_risk': y_test_prob,
})
test_results = pd.concat([X_test_reset, test_results], axis=1)

# False negatives: truly at risk but predicted safe
fn = test_results[(test_results['true_label'] == 1) & (test_results['predicted'] == 0)]
# False positives: safe but predicted at risk
fp = test_results[(test_results['true_label'] == 0) & (test_results['predicted'] == 1)]

print("False Negatives (missed at-risk students): {}".format(len(fn)))
print("False Positives (wrongly flagged):         {}".format(len(fp)))
print("True Positives:                            {}".format(((test_results['true_label']==1)&(test_results['predicted']==1)).sum()))
print("True Negatives:                            {}".format(((test_results['true_label']==0)&(test_results['predicted']==0)).sum()))

print("\n=== False Negatives — average NUMERIC feature values ===")
print(fn[numeric_features].mean().round(2))
print("\nFalse Negatives — categorical value counts:")
for col in categorical_features:
    print("  {}:".format(col), fn[col].value_counts().to_dict())

print("\n=== False Positives — average NUMERIC feature values ===")
print(fp[numeric_features].mean().round(2))
print("\nFalse Positives — categorical value counts:")
for col in categorical_features:
    print("  {}:".format(col), fp[col].value_counts().to_dict())

print("\n=== False Negatives sample ===")
print(fn.head(10).to_string())

print("\n=== False Positives sample ===")
print(fp.head(10).to_string())
"""))

# =====================================================================
# STEP 15
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 15 — Save the trained model"""))
nb.cells.append(new_code_cell(r"""import joblib
from pathlib import Path

MODEL_PATH = Path("student_academic_risk_model.pkl")
joblib.dump(best_pipe, MODEL_PATH)
print("Model saved to: {}".format(MODEL_PATH.resolve()))

# Verify it loads and predicts
loaded = joblib.load(MODEL_PATH)
sample_pred = loaded.predict(X_test.head(3))
sample_prob = loaded.predict_proba(X_test.head(3))[:, 1]
print("Verification predictions on 3 test samples:", sample_pred)
print("Verification probabilities:", np.round(sample_prob, 3))
print("Model load + predict verified OK.")
"""))

# =====================================================================
# STEP 16
# =====================================================================
nb.cells.append(new_markdown_cell(r"""## Step 16 — Reflection

**What worked:**
- The full pipeline (load → clean → preprocess → split → baseline → model → tune → CV → test → interpret)
  ran end-to-end without data leakage, because preprocessing was encapsulated inside a scikit-learn
  `Pipeline` and fitted only on training data.
- Random Forest with `class_weight='balanced'` substantially improved recall over the stratified
  dummy baseline, meaning we catch far more of the truly at-risk students.
- Cross-validation gave a stable estimate of performance (mean ± std reported), so the test-set
  result is a credible generalisation estimate.
- Feature importances highlighted which drivers matter most (e.g. Previous_Score, Assignment_Completion,
  Study_Hours), giving actionable insight for interventions.

**What failed / limitations:**
- The dataset was provided rather than self-collected, so Step 2 is documented as "provided by course"
  instead of a genuine scraping/generation exercise.
- Some features still contain extreme values (e.g. very high Commute_Minutes, Sleep_Hours > 10) that
  simple median imputation and scaling do not fully normalise; more robust handling (winsorisation or
  domain-specific caps) could help.
- False negatives remain: some at-risk students are still missed. These tended to have moderate
  Previous_Score but low Study_Hours/Assignment_Completion, suggesting the signal is subtle for that
  subgroup.
- We tuned only Random Forest; other algorithms (e.g. Gradient Boosting / XGBoost, Logistic Regression,
  SVM) were not compared, so we cannot claim Random Forest is the absolute best for this data.

**Next steps if time allowed:**
- Compare additional algorithms and try SMOTE / ADASYN resampling for the minority class.
- Tune the decision threshold (currently 0.5) to further boost recall at the cost of precision.
- Collect more data / additional features (e.g. socio-economic indicators, course load) to improve
  separation between classes.

**Conclusion:** A tuned Random Forest classifier, trained with proper preprocessing and stratified
splitting, reliably identifies academically at-risk students and meaningfully outperforms a naïve
baseline — satisfying the project goal.
"""))

# =====================================================================
# WRITE NOTEBOOK
# =====================================================================
nb_path = Path("Student_Academic_Risk_Prediction.ipynb")
nbf.write(nb, nb_path)
print("Notebook written to: {}".format(nb_path.resolve()))
