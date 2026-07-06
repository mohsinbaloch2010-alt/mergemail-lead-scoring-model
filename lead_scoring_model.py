"""
LEAD-SCORING MODEL: Predicting Response to Outreach Campaigns
================================================================
Author: Mohsin Baloch

BUSINESS CONTEXT
----------------
This project was motivated by a real RE'YAD LEY cold-email campaign sent to
32 US appliance-repair businesses via MergeMail. The campaign produced a
0% reply rate (3 emails bounced due to server issues, the remaining 29 were
delivered but never got a response). That result raised a real business
question: which lead attributes actually predict response likelihood, so
future outreach can be targeted more effectively?

With only 32 real leads and zero replies among them, there wasn't enough
signal to train a model directly on that data (a classifier needs examples
of both outcomes to learn from). So this project uses the UCI Bank
Marketing dataset (Moro et al., 2014) as a stand-in: it's real telemarketing
outreach data with the exact same structure as our problem -- a business
contacts a lead, and the lead either responds positively or doesn't.

The modeling approach here (logistic regression, feature engineering,
leakage-aware evaluation) is exactly what would be applied to a larger
RE'YAD LEY campaign once enough volume exists to have real signal.

DATASET
-------
Source: UCI Machine Learning Repository - Bank Marketing
Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset].
41,188 telemarketing contacts, target 'y' = did the client subscribe
to a term deposit (yes/no) -- structurally identical to "did the lead
respond" in a cold outreach context.

IMPORTANT NOTE ON DATA LEAKAGE
-------------------------------
The dataset includes a 'duration' column (length of the phone call in
seconds). The dataset's own documentation flags this: duration is only
known AFTER the call happens, and it's almost perfectly correlated with
the outcome (0-second calls never convert). Using it would make the model
look artificially good while being useless for real-world prediction,
since you can't know call duration before you've already called someone.
We drop it deliberately -- this is the same discipline needed when
building a real lead-scoring model: only use features known BEFORE contact.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 0. SET UP PATHS (works no matter how this script is launched --
#    IDLE, double-click, command line, etc. -- because it always looks
#    for data/ and outputs/ next to THIS file, not the current working
#    directory)
# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "data", "bank-additional-full.csv")
OUTPUTS_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print("Dataset shape:", df.shape)
print("\nTarget balance:")
print(df["y"].value_counts(normalize=True))

# ----------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ----------------------------------------------------------------------
# Drop leakage column (see note above) and columns that are pure
# macro-economic indicators not tied to individual lead behavior; keep
# the ones most analogous to a real lead-scoring scenario.
df = df.drop(columns=["duration"])

# Encode target
df["target"] = (df["y"] == "yes").astype(int)
df = df.drop(columns=["y"])

# Recode 'pdays' -- 999 means "never contacted before"; turn this into
# a clean binary flag plus a numeric value only for those who were
# contacted before (avoids the model treating 999 as a huge numeric gap)
df["was_previously_contacted"] = (df["pdays"] != 999).astype(int)
df["pdays_clean"] = df["pdays"].replace(999, 0)
df = df.drop(columns=["pdays"])

# Separate feature types
categorical_cols = ["job", "marital", "education", "default", "housing",
                     "loan", "contact", "month", "day_of_week", "poutcome"]
numeric_cols = ["age", "campaign", "pdays_clean", "previous",
                 "was_previously_contacted", "emp.var.rate",
                 "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

# One-hot encode categoricals
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df_encoded.drop(columns=["target"])
y = df_encoded["target"]

print("\nFinal feature count:", X.shape[1])

# ----------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ----------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Scale numeric features (logistic regression coefficients are only
# comparable to each other when features are on the same scale)
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

# ----------------------------------------------------------------------
# 4. TRAIN MODEL
# ----------------------------------------------------------------------
# class_weight='balanced' compensates for the ~89/11 class imbalance so
# the model doesn't just learn to predict "no" every time.
model = LogisticRegression(max_iter=2000, class_weight="balanced")
model.fit(X_train_scaled, y_train)

# ----------------------------------------------------------------------
# 5. EVALUATE
# ----------------------------------------------------------------------
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_test, y_pred, target_names=["No response", "Responded"]))

auc = roc_auc_score(y_test, y_proba)
print(f"ROC-AUC: {auc:.3f}")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Save metrics to a text file for the README / portfolio writeup
with open(os.path.join(OUTPUTS_DIR, "metrics_report.txt"), "w") as f:
    f.write("LEAD-SCORING MODEL - EVALUATION METRICS\n")
    f.write("=" * 50 + "\n\n")
    f.write(classification_report(y_test, y_pred, target_names=["No response", "Responded"]))
    f.write(f"\nROC-AUC: {auc:.3f}\n")
    f.write(f"\nConfusion Matrix:\n{cm}\n")

# ----------------------------------------------------------------------
# 6. INTERPRET THE MODEL - which factors raise/lower response odds
# ----------------------------------------------------------------------
coef_df = pd.DataFrame({
    "feature": X.columns,
    "coefficient": model.coef_[0]
}).sort_values("coefficient", ascending=False)

print("\nTop 10 factors INCREASING response likelihood:")
print(coef_df.head(10).to_string(index=False))

print("\nTop 10 factors DECREASING response likelihood:")
print(coef_df.tail(10).to_string(index=False))

coef_df.to_csv(os.path.join(OUTPUTS_DIR, "feature_coefficients.csv"), index=False)

# ----------------------------------------------------------------------
# 7. VISUALIZATIONS
# ----------------------------------------------------------------------
# 7a. Top feature effects (business-facing chart)
top_n = 12
plot_df = pd.concat([coef_df.head(top_n // 2), coef_df.tail(top_n // 2)])
plt.figure(figsize=(9, 6))
colors = ["#2E7D32" if c > 0 else "#C62828" for c in plot_df["coefficient"]]
plt.barh(plot_df["feature"], plot_df["coefficient"], color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Effect on log-odds of responding")
plt.title("What Drives a Lead to Respond? (Top +/- Factors)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "feature_importance.png"), dpi=150)
plt.close()

# 7b. ROC curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f"Model (AUC = {auc:.3f})", color="#1565C0")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Lead Response Prediction")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "roc_curve.png"), dpi=150)
plt.close()

print("\nSaved: outputs/feature_importance.png, outputs/roc_curve.png, "
      "outputs/metrics_report.txt, outputs/feature_coefficients.csv")
print("\nDone.")
