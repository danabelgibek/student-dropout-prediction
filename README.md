# Predicting Student Dropout with Logistic Regression

Can we identify university students at risk of dropping out early? In this project, I analyzed data on **3,630 students** from a Portuguese higher education institution (UCI Machine Learning Repository) and built logistic regression models using features known at enrollment and after the first semester.

**Main result:** The full logistic regression model achieves a **test accuracy of 89.1%** and identifies **81.2% of actual dropouts (Recall = 0.812)** on unseen test data. Strong first-semester academic performance and up-to-date tuition payments substantially lower the odds of dropout, while older age at enrollment and male gender are associated with higher risk.

This project was developed for **SDS307 Modern Regression Analysis** (SDU University). The complete report is available in [`HW2_Belgibek_Dana.pdf`](HW2_Belgibek_Dana.pdf).

---

## Data & Preprocessing
- **Source:** [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697) (UCI Machine Learning Repository, Polytechnic Institute of Portalegre).
- **Filtering:** From 4,424 raw student records, 794 `Enrolled` students (whose final outcome is still unknown) were removed, leaving **3,630 students**: 2,209 graduates (`0`, 61%) and 1,421 dropouts (`1`, 39%).
- **Feature Selection (14 core features $\rightarrow$ 30 encoded columns):**
  - *Numeric (6):* Age at enrollment, admission grade, previous qualification grade, 1st-semester approved units, 1st-semester average grade, unemployment rate.
  - *Binary (6):* Gender, scholarship holder, debtor status, tuition fees up to date, displaced status, daytime/evening attendance.
  - *Categorical (2):* Marital status (grouped into `single`, `married`, `other`) and academic course (17 programs).
  - *Leakage/collinearity prevention:* 2nd-semester grades were excluded to allow early intervention and avoid high collinearity ($r = 0.92$ with 1st-semester approved units).
- **Splitting & Scaling:** 70/30 stratified train-test split (`random_state=42`), standardized with `StandardScaler` fitted strictly on the training set.

---

## Results

### Model Comparison

| Model / Regularization | Features | Test Accuracy | Test Recall | Missed Dropouts (FN) |
| :--- | :---: | :---: | :---: | :---: |
| **Simple Model** (Age + 1st sem approved units) | 2 | 0.838 | — | — |
| **Full Model ($C = 0.01$, strong penalty)** | 30 | 0.882 | 0.779 | 94 |
| **Full Model ($C = 1$, selected)** | 30 | **0.891** | **0.812** | **80** |
| **Full Model ($C = 100$, weak penalty)** | 30 | 0.892 | 0.815 | 79 |

### Full Model Test Metrics ($C = 1$, threshold = 0.5)

| Metric | Value | Interpretation |
| :--- | :---: | :--- |
| **Accuracy** | **0.891** | Overall share of correct predictions (`970 / 1,089`) |
| **Recall** | **0.812** | Share of actual dropouts caught (`346 / 426`) — primary metric |
| **Precision** | **0.899** | Share of predicted dropouts who actually dropped out (`346 / 385`) |
| **Specificity** | **0.941** | Share of graduates correctly identified (`624 / 663`) |
| **F1 Score** | **0.853** | Harmonic mean of precision and recall |

---

## Key Findings
- **First-semester performance is decisive:** Each additional standard deviation (~3.2 units) in approved 1st-semester courses lowers dropout odds by roughly **4–6x** (odds ratio `0.16` in the simple model, `0.24` in the full model).
- **Financial stability matters:** Students with up-to-date tuition fees have substantially lower odds of dropping out (standardized odds ratio `0.38`).
- **Demographics:** Older age at enrollment increases dropout risk (odds ratio `1.76`). While male students drop out much more frequently in raw numbers (56% vs. 30%), controlling for academic and financial factors reduces the gender odds ratio to `1.34`.
- **Regularization trade-off:** Strong regularization ($C = 0.01$) shrinks coefficients too aggressively and misses 14 additional at-risk students compared to $C = 1$.

---

## Repository Structure

```
student-dropout-prediction/
├── README.md
├── HW2_Belgibek_Dana.py    # full analysis: preprocessing, models, metrics, figures
└── HW2_Belgibek_Dana.pdf   # written report
```

---

## How to Run

1. Download `data.csv` from the [UCI Repository](https://archive.ics.uci.edu/dataset/697) and place it in the same folder as the script.
2. Install the dependencies and run the script:

```bash
pip install pandas numpy matplotlib scikit-learn
python HW2_Belgibek_Dana.py
```

---

## Notes

Developed as part of **SDS307 Modern Regression Analysis** at SDU University.

**Author:** Dana Belgibek
