# -*- coding: utf-8 -*-


# SDS 307 Homework 2
# Dataset: Predict Students' Dropout and Academic Success
# Question: can we predict whether a student drops out?

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score

# Task 1. Describe the data
df = pd.read_csv("data.csv", sep=";")
df.columns = df.columns.str.strip()          # one column name has an extra tab
print("Raw data:", df.shape)
print(df["Target"].value_counts())

# Target: 1 = Dropout, 0 = Graduate.
# "Enrolled" students are still studying, so we do not know their result yet that's why  we remove them.
df = df[df["Target"] != "Enrolled"].copy()
df["dropout"] = (df["Target"] == "Dropout").astype(int)
print("\nAfter removing 'Enrolled':", df.shape)
print(df["dropout"].value_counts())
print("Share of dropouts:", round(df["dropout"].mean(), 3))

df.columns

plt.figure(figsize=(5, 3.5))
df["dropout"].value_counts().sort_index().plot(kind="bar")
plt.xticks([0, 1], ["Graduate (0)", "Dropout (1)"], rotation=0)
plt.ylabel("Number of students")
plt.title("Class balance")
plt.tight_layout()
plt.savefig("fig1_class_balance.png", dpi=200)
plt.show()

# Task 2. Clean the data
print("\nMissing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

# 2nd-semester results almost repeat the 1st semester
print("Correlation 1st vs 2nd sem approved:",
      round(df["Curricular units 1st sem (approved)"].corr(df["Curricular units 2nd sem (approved)"]), 2))

#  keep features known at enrollment + results of the 1st semester
numeric = ["Age at enrollment", "Admission grade", "Previous qualification (grade)",
           "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
           "Unemployment rate"]
binary = ["Gender", "Scholarship holder", "Debtor", "Tuition fees up to date",
          "Displaced", "Daytime/evening attendance"]
categorical = ["Marital status", "Course"]

print(df[numeric + binary].corrwith(df["dropout"]).round(2))   # correlation of each feature with dropout

# most students are single, so we make 3 groups
df["Marital status"] = df["Marital status"].replace({1: "single", 2: "married"})
df.loc[~df["Marital status"].isin(["single", "married"]), "Marital status"] = "other"

# replace codes with names (from the UCI description)
course_names = {33: "Biofuel", 171: "Animation", 8014: "Social Service (evening)", 9003: "Agronomy",
                9070: "Communication Design", 9085: "Veterinary Nursing", 9119: "Informatics",
                9130: "Equiniculture", 9147: "Management", 9238: "Social Service", 9254: "Tourism",
                9500: "Nursing", 9556: "Oral Hygiene", 9670: "Advertising", 9773: "Journalism",
                9853: "Basic Education", 9991: "Management (evening)"}
df["Course"] = df["Course"].map(course_names)
X = df[numeric + binary + categorical]
X = pd.get_dummies(X, columns=categorical, drop_first=True, dtype=int)
y = df["dropout"]
print("Number of features after dummy variables:", X.shape[1])

# Task 3. Split 70/30 with stratify

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print("\nTrain:", X_train.shape, "| Test:", X_test.shape)
print("Dropout share in train:", round(y_train.mean(), 3), "| in test:", round(y_test.mean(), 3))

scaler = StandardScaler()
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

# Task 4. Simple model with 2 features
simple = ["Age at enrollment", "Curricular units 1st sem (approved)"]
model_simple = LogisticRegression()
model_simple.fit(X_train_s[simple], y_train)

table = pd.DataFrame({"coefficient": model_simple.coef_[0],
                      "odds ratio exp(b)": np.exp(model_simple.coef_[0])}, index=simple)
print("\nSimple model, intercept:", round(model_simple.intercept_[0], 3))
print(table.round(3))
# Features are scaled, so each odds ratio is for +1 standard deviation of the feature
print("Standard deviations (train):")
print(X_train[simple].std().round(2))
print("Simple model test accuracy:", round(accuracy_score(y_test, model_simple.predict(X_test_s[simple])), 3))

# Task 5. Full model with all features
model_full = LogisticRegression(max_iter=1000)
model_full.fit(X_train_s, y_train)

prob = model_full.predict_proba(X_test_s)[:, 1]      # probability of dropout
pred = (prob >= 0.5).astype(int)

five = pd.DataFrame({"true class": y_test.values[:5],
                     "P(dropout)": prob[:5].round(3),
                     "predicted class": pred[:5]})
print("\n5 test students:")
print(five)

cm = confusion_matrix(y_test, pred)
print("\nConfusion matrix (rows = true, columns = predicted):")
print(pd.DataFrame(cm, index=["true 0", "true 1"], columns=["pred 0", "pred 1"]))
print("Test accuracy (full model):", round(accuracy_score(y_test, pred), 3))

# The confusion matrix explained (positive class = 1 = dropout)
tn, fp, fn, tp = cm.ravel()
print("\nTN (graduate, predicted graduate):", tn)
print("FP (graduate, predicted dropout - false alarm):", fp)
print("FN (dropout, predicted graduate - missed dropout):", fn)
print("TP (dropout, predicted dropout):", tp)

recall = tp / (tp + fn)            # share of real dropouts the model found
precision = tp / (tp + fp)         # share of predicted dropouts that really dropped out
specificity = tn / (tn + fp)       # share of graduates the model got right
f1 = 2 * precision * recall / (precision + recall)
print("Recall:", round(recall, 3))
print("Precision:", round(precision, 3))
print("Specificity:", round(specificity, 3))
print("F1:", round(f1, 3))

plt.figure(figsize=(4, 3.5))
plt.imshow(cm, cmap="Blues")
labels = [["TN", "FP"], ["FN", "TP"]]
for i in range(2):
    for j in range(2):
        plt.text(j, i, labels[i][j] + "\n" + str(cm[i, j]), ha="center", va="center")
plt.xticks([0, 1], ["Graduate", "Dropout"])
plt.yticks([0, 1], ["Graduate", "Dropout"])
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.title("Confusion matrix (test set)")
plt.tight_layout()
plt.savefig("fig2_confusion_matrix.png", dpi=200)
plt.show()

coef_full = pd.DataFrame({"coefficient": model_full.coef_[0],
                          "odds ratio": np.exp(model_full.coef_[0])}, index=X.columns)
print("\nFull model, 10 largest coefficients by size:")
print(coef_full.reindex(coef_full["coefficient"].abs().sort_values(ascending=False).index).head(10).round(3))

print("\nDropout share by gender (0 = female, 1 = male):")
print(df.groupby("Gender")["dropout"].mean().round(2))
print("Odds ratios used in the report:")
print(coef_full.loc[["Gender", "Curricular units 1st sem (grade)", "Curricular units 1st sem (approved)",
                     "Tuition fees up to date", "Age at enrollment"], "odds ratio"].round(2))

# Odds ratios per 1 unit of the ORIGINAL feature
or_unit = pd.Series(np.exp(model_full.coef_[0] / scaler.scale_), index=X.columns)
print("\nOdds ratios per original unit (binary: 1 vs 0):")
print(or_unit[["Gender", "Tuition fees up to date", "Debtor", "Scholarship holder"]].round(2))

# Raw odds ratio male vs female (no other features), to compare with the model
p_male = df.loc[df["Gender"] == 1, "dropout"].mean()
p_female = df.loc[df["Gender"] == 0, "dropout"].mean()
print("Raw odds ratio male vs female:", round((p_male / (1 - p_male)) / (p_female / (1 - p_female)), 2))

# Task 6. Regularization: C = 0.01, 1, 100 (C = 1/lambda)
print("\nRegularization:")
rows = []
for C in [0.01, 1, 100]:
    m = LogisticRegression(C=C, max_iter=1000)
    m.fit(X_train_s, y_train)
    y_pred = m.predict(X_test_s)                         # threshold 0.5
    print("C =", C, "confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    rows.append({"C": C,
                 "test accuracy": round(accuracy_score(y_test, y_pred), 3),
                 "test recall": round(recall_score(y_test, y_pred), 3),
                 "mean |coef|": round(np.abs(m.coef_[0]).mean(), 3),
                 "max |coef|": round(np.abs(m.coef_[0]).max(), 3)})
print(pd.DataFrame(rows).to_string(index=False))
